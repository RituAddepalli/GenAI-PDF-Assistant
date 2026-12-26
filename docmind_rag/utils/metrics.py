import re
import numpy as np

from docmind_rag.config.settings import (
    embedding_model,
    CONF_WEIGHT_RERANKER,
    CONF_WEIGHT_RECALL,
    CONF_WEIGHT_KEYWORD,
)


# ============================================================
# KEYWORD OVERLAP
# ============================================================

def keyword_overlap(answer: str, context_chunks: list) -> float:
    if not answer or not context_chunks:
        return 0.0
    text   = " ".join(context_chunks).lower()
    answer = answer.lower().strip()
    if answer in text:
        return 1.0
    a = set(answer.split())
    c = set(text.split())
    if not a:
        return 0.0
    return len(a & c) / len(a)


# ============================================================
# CONFIDENCE (0–1) for accepted answers
#   CONF_WEIGHT_RERANKER × reranker relevance (sigmoid of the top
#                          CrossEncoder logit → 0–1)
# + CONF_WEIGHT_RECALL   × recall@k
# + CONF_WEIGHT_KEYWORD  × answer/context keyword overlap
# (Min-max normalising the top score against all scores was dropped:
#  the top score is always the max, so that term was always 1.0.)
# ============================================================

def compute_confidence(reranker_top: float, recall_score: float,
                       answer: str, context_chunks: list) -> float:
    normalized = float(1.0 / (1.0 + np.exp(-reranker_top)))

    rec = min(recall_score / 100.0, 1.0)
    kw  = keyword_overlap(answer, context_chunks)
    confidence = (
        CONF_WEIGHT_RERANKER * normalized +
        CONF_WEIGHT_RECALL   * rec +
        CONF_WEIGHT_KEYWORD  * kw
    )
    print(f"[Confidence] normalized={normalized:.3f} rec={rec:.3f} "
          f"kw={kw:.3f} → {confidence:.3f}")
    return round(confidence, 4)


# ============================================================
# compute_answer_grounding
# Word-overlap grounding (percentage 0–100).
# Refusal answers return sentinel 75.0 — above the hallucination
# gate threshold, preventing false rejections of correct refusals.
# ============================================================

def compute_answer_grounding(answer: str, context_chunks: list,
                             question: str = "") -> float:
    if not answer:
        return 0.0

    # Refusal sentinel — avoids polluting grounding metric with
    # function words that happen to appear in any document
    refusal_phrases = [
        "not present",
        "not mentioned",
        "not available",
        "no information",
        "cannot find",
        "not in the document"
    ]

    if any(p in answer.lower() for p in refusal_phrases):
        print(f"[Grounding] Refusal answer detected → returning sentinel 75.0")
        return 75.0
    if not context_chunks:
        return 0.0

    try:
        context_text  = " ".join(context_chunks).lower()
        context_words = set(re.findall(r'\b[a-z0-9%\-]{2,}\b', context_text))
        answer_words  = set(re.findall(r'\b[a-z0-9%\-]{2,}\b', answer.lower()))
        if not answer_words:
            return 0.0
        overlap = answer_words & context_words
        return round(len(overlap) / len(answer_words) * 100, 1)
    except Exception:
        return 0.0


# ============================================================
# RETRIEVAL METRICS
# ============================================================

def _doc_text(d) -> str:
    """Accept both LangChain Documents and plain strings."""
    return d.page_content if hasattr(d, "page_content") else str(d)


def compute_retrieval_score(question: str, docs: list) -> float:
    try:
        q_embed = embedding_model.embed_query(question)
        sims    = []
        for d in docs:
            d_embed = embedding_model.embed_query(_doc_text(d)[:300])
            sim = np.dot(q_embed, d_embed) / (
                np.linalg.norm(q_embed) * np.linalg.norm(d_embed) + 1e-8)
            sims.append(sim)
        if not sims:
            return 0.0
        max_sim  = float(np.max(sims))
        top3     = sorted(sims, reverse=True)[:3]
        mean_top = float(np.mean(top3))
        return round((0.7 * max_sim + 0.3 * mean_top) * 100, 2)
    except Exception:
        return 0.0


def compute_context_precision(question: str, docs: list,
                              threshold: float = 0.35) -> float:
    try:
        q_embed = embedding_model.embed_query(question)
        sims    = []
        for d in docs:
            d_embed = embedding_model.embed_query(_doc_text(d)[:300])
            sim = np.dot(q_embed, d_embed) / (
                np.linalg.norm(q_embed) * np.linalg.norm(d_embed) + 1e-8)
            sims.append(sim)
        if not sims:
            return 0.0
        avg_sim           = float(np.mean(sims))
        max_sim            = float(np.max(sims))
        adaptive_threshold = min(threshold, max(max_sim * 0.60, avg_sim * 0.80))
        relevant           = sum(1 for s in sims if s >= adaptive_threshold)
        return round(relevant / len(sims) * 100, 1)
    except Exception:
        return 0.0

# Embeddings of chunk prefixes (first 300 chars), keyed by the prefix itself.
# A PDF's 497 chunks were embedded one call at a time on every question
# (≈12 s per recall@k, twice per question); now they are embedded once, in a batch.
_prefix_vecs: dict = {}
_PREFIX_CACHE_MAX = 5000


def _prefix_embeddings(texts: list) -> np.ndarray:
    prefixes = [t[:300] for t in texts]
    todo = list(dict.fromkeys(p for p in prefixes if p not in _prefix_vecs))
    if todo:
        if len(_prefix_vecs) + len(todo) > _PREFIX_CACHE_MAX:
            _prefix_vecs.clear()
        for p, v in zip(todo, embedding_model.embed_documents(todo)):
            _prefix_vecs[p] = np.asarray(v, dtype=np.float32)
    if not prefixes:
        return np.zeros((0, 1), dtype=np.float32)
    return np.stack([_prefix_vecs[p] for p in prefixes])


def prefix_embeddings(texts: list) -> np.ndarray:
    """Public: the prefix embedding matrix for `texts` (computed once, then cached)."""
    return _prefix_embeddings(texts)


def load_prefix_embeddings(texts: list, matrix) -> None:
    """Fill the prefix cache from a saved matrix (rows aligned with `texts`)."""
    if len(matrix) != len(texts):
        return
    for t, v in zip(texts, matrix):
        _prefix_vecs[t[:300]] = np.asarray(v, dtype=np.float32)


def embedding_similarities(question: str, texts: list, q_embed=None) -> list:
    """Cosine similarity between the question and each text (first 300 chars).
    The same measure compute_recall_at_k uses to pick its 'oracle' chunk."""
    if not texts:
        return []
    if q_embed is None:
        q_embed = embedding_model.embed_query(question)
    q = np.asarray(q_embed, dtype=np.float32)
    m = _prefix_embeddings(texts)
    sims = m @ q / (np.linalg.norm(m, axis=1) * np.linalg.norm(q) + 1e-8)
    return [float(s) for s in sims]


def compute_recall_at_k(question: str, docs: list,
                        all_chunks: list, k: int = 10) -> float:
    try:
        q_embed  = embedding_model.embed_query(question)
        texts    = [chunk if isinstance(chunk, str) else str(chunk) for chunk in all_chunks]
        all_sims = list(zip(embedding_similarities(question, texts, q_embed), texts))

        if not all_sims:
            return 0.0

        all_sims.sort(key=lambda x: x[0], reverse=True)
        oracle_sim   = all_sims[0][0]
        oracle_chunk = all_sims[0][1]

        if oracle_sim < 0.01:
            return 0.0

        # 🔥 SAFE conversion for docs
        doc_texts = [
            d.page_content if hasattr(d, "page_content") else str(d)
            for d in docs
        ]

        retrieved_fps = set(text[:100] for text in doc_texts)

        if oracle_chunk[:100] in retrieved_fps:
            print(f"[Recall@{k}] ✅ Oracle chunk retrieved! score=100%")
            return 100.0

        best_retrieved_sim = max(embedding_similarities(question, doc_texts, q_embed)) \
            if doc_texts else 0.0

        soft_score = round((best_retrieved_sim / oracle_sim) * 100, 1)
        print(f"[Recall@{k}] oracle={oracle_sim:.3f} | "
              f"best_retrieved={best_retrieved_sim:.3f} | score={soft_score}%")

        return min(soft_score, 99.9)

    except Exception as e:
        print(f"[Recall@K] error: {e}")
        return 0.0


# Borderline-answer verifier (node_qa trust gate, when USE_LLM_VERIFY is on).
def llm_verify_answer(question: str, answer: str,
                      context_chunks: list) -> bool:
    from docmind_rag.models.llm import call_llama
    context = "\n\n".join(context_chunks[:3])
    prompt  = (
        f"Context:\n{context[:2000]}\n\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n\n"
        f"Is this answer supported by the context above?\n"
        f"Rules:\n"
        f"- Paraphrases are valid support\n"
        f"- Partial answers are valid if they answer the question\n"
        f"- A Yes/No + evidence is valid for verification questions\n"
        f"Reply ONLY: YES or NO"
    )
    try:
        resp = call_llama(prompt, temperature=0.0)
        return "YES" in resp.upper()
    except Exception:
        return True
