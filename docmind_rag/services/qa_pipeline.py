import time
import re
import os
import json
import hashlib

from docmind_rag.config.settings import (
    MAX_WORKERS, FACTUAL_TOP_K,
    RETRIEVE_K, MIN_RETRIEVED_CHUNKS, RECALL_SAFETY_NET_BELOW, SAFETY_NET_MAX_CHUNKS,
    RERANKER_REJECT_BELOW, LLM_CONTEXT_CHUNKS,
    CONTEXT_CHARS, MULTIPART_CONTEXT_CHARS, DIRECT_QA_CONTEXT_CHARS,
    DIRECT_QA_MAX_WORDS, DIRECT_QA_MIN_RECALL,
    FACTUAL_MIN_GROUNDING, VERIFICATION_MIN_GROUNDING,
    TRUST_MIN_RECALL, TRUST_MIN_GROUNDING,
    SHORT_ANSWER_MAX_WORDS, SHORT_ANSWER_MIN_GROUNDING,
    TRUST_ACCEPT_RECALL, TRUST_ACCEPT_GROUNDING,
    USE_LLM_VERIFY, NUMERIC_MISMATCH_PENALTY, EVIDENCE_TOP_CHUNKS, EVIDENCE_PART_CHUNKS,
)
from docmind_rag.core.state import DocState
from docmind_rag.core.prompts import QA_PROMPT, DOC_SUMMARY_PROMPT, SECTION_SUMMARY_PROMPT, MERGE_PROMPT
from docmind_rag.config import settings as _cfg
from docmind_rag.models.llm import call_llama_streaming, is_llm_error
from docmind_rag.models.embeddings import build_faiss_index
from docmind_rag.models.reranker import rerank_docs, protect_exact_matches
from docmind_rag.services.extraction import extract_pdf_parallel
from docmind_rag.services.chunking import semantic_chunk, raptor_summarize, _summary_cache
from docmind_rag.services.retrieval import multi_query_retrieve
from docmind_rag.services.agent import evidence_agent, split_question
from docmind_rag.events.events import emit_event
from docmind_rag.utils import timing
from docmind_rag.utils.helpers import get_pdf_hash, clean_artifacts, clean_chunk_text, normalize_answer
from docmind_rag.utils.text import (
    classify_from_context,
    is_summary_request,
    reorder_by_question,
    normalize_text,
    extract_numeric_answer,
)
from docmind_rag.utils.metrics import (
    compute_answer_grounding,
    compute_retrieval_score,
    compute_context_precision,
    compute_recall_at_k,
    embedding_similarities,
    compute_confidence,
    llm_verify_answer,
)


NOT_PRESENT     = "This information is not present in the document."
LLM_UNAVAILABLE = ("The language model is unavailable right now "
                   "(is Ollama running with the configured model?).")

_REFUSAL_PHRASES = [
    "not present",
    "not mentioned",
    "not available",
    "no information",
    "cannot find",
    "not in the document",
]

# Questions that ask for a number as the answer (used by the numeric cross-check)
_ASKS_FOR_NUMBER = re.compile(
    r'\b(how many|how much|how long|how old|what (?:percentage|percent|number|amount|'
    r'rate|value|score|accuracy|count|total)|percentage of|number of)\b', re.IGNORECASE)


def _is_refusal(text: str) -> bool:
    return any(p in text.lower() for p in _REFUSAL_PHRASES)


# ============================================================
# LOCAL HELPERS
# ============================================================

def clean_context_for_llm(chunks):
    cleaned_chunks = []
    for chunk in chunks:
        lines = chunk.split("\n")
        filtered_lines = []
        for line in lines:
            line_strip = line.strip()
            is_question_like = (
                line_strip.endswith("?") or
                (len(line_strip.split()) < 15 and "?" in line_strip)
            )
            if is_question_like:
                continue
            filtered_lines.append(line)
        cleaned_chunks.append("\n".join(filtered_lines))
    return cleaned_chunks


# ============================================================
# SEMANTIC SAFETY NET
# When recall is low, the reranker has dropped the chunks the embedding
# model rates closest to the question. Recover a few of them from the
# ORIGINAL candidate pool (no new retrieval) and append them after the
# reranked chunks, so the reranker's order is preserved.
# ============================================================

def _chunk_fp(d) -> str:
    """Duplicate fingerprint — same 120-char rule as protect_exact_matches."""
    text = d.page_content if hasattr(d, "page_content") else str(d)
    return text[:120].strip()


def _semantic_safety_net(question: str, candidates: list, rerank_scores: list,
                         retrieved: list) -> list:
    """Return the candidates to append (at most SAFETY_NET_MAX_CHUNKS).

    candidates     — the pre-rerank pool from the initial hybrid retrieval
    rerank_scores  — CrossEncoder scores aligned with `candidates`
                     ([] if the reranker failed)
    retrieved      — the current final set (reranked + protected / fallback)
    """
    kept = {_chunk_fp(d) for d in retrieved}
    pool, seen = [], set()
    for i, d in enumerate(candidates):
        fp = _chunk_fp(d)
        if fp in kept or fp in seen:
            continue
        # Skip candidates the reranker judged clearly irrelevant
        if rerank_scores and i < len(rerank_scores) \
                and rerank_scores[i] < RERANKER_REJECT_BELOW:
            continue
        seen.add(fp)
        pool.append(d)
    if not pool:
        return []

    texts  = [d.page_content if hasattr(d, "page_content") else str(d) for d in pool]
    sims   = embedding_similarities(question, texts)
    ranked = sorted(range(len(pool)), key=lambda i: sims[i], reverse=True)
    return [pool[i] for i in ranked[:SAFETY_NET_MAX_CHUNKS]]


# ============================================================
# NUMERIC INTENT DETECTION
# ============================================================

def _extract_numbers(text: str) -> list:
    return re.findall(r'\b\d+\b', text)


def _detect_numeric_intent(question: str, chunks: list) -> str:
    """
    Detect NAVIGATIONAL or POSITIONAL from chunk structure.
    Generic — no hardcoded section words.
    """
    numbers = _extract_numbers(question)
    if not numbers:
        return "NONE"

    q_words = set(question.lower().split())

    for chunk in chunks:
        lines = [l.strip() for l in chunk.split("\n") if l.strip()]
        if not lines:
            continue
        # chunks may have no newlines — take first 10 tokens as heading proxy
        first_line = " ".join(lines[0].split()[:10]).lower()
        line_words = set(first_line.split())
        overlap    = len(q_words & line_words)
        num_found  = any(re.search(rf'\b{re.escape(num)}\b', first_line) for num in numbers)

        if num_found:
            print(f"[NavDebug] first_line='{first_line}' | overlap={overlap} | words={len(first_line.split())}")

        if num_found and overlap >= 2:  # ← remove word count check entirely
            return "NAVIGATIONAL"
    for chunk in chunks:
        lines       = [l.strip() for l in chunk.split("\n") if l.strip()]
        short_lines = [l for l in lines if len(l.split()) <= 12]
        if len(short_lines) >= 3:
            first = lines[0].lower() if lines else ""
            if not any(re.search(rf'\b{re.escape(num)}\b', first) for num in numbers):
                return "POSITIONAL"

    return "NONE"


def _navigate_full_chunks(question: str, all_raw_chunks: list) -> str:
    numbers = _extract_numbers(question)
    if not numbers:
        return ""

    q_words    = set(question.lower().split())
    candidates = []

    for chunk in all_raw_chunks:
        lines = [l.strip() for l in chunk.split("\n") if l.strip()]
        if not lines:
            continue

        first_line  = " ".join(lines[0].split()[:10])
        first_lower = first_line.lower()

        for num in numbers:
            if not re.search(rf'\b{re.escape(num)}\b', first_lower):
                continue

            line_words = set(first_lower.split())
            overlap    = len(q_words & line_words)

            if overlap >= 2:
                # generic scoring (NO hardcoding)
                has_number = num in first_lower
                score = overlap + (2 if has_number else 0)

                candidates.append((first_line, score))

    if not candidates:
        return ""

    # pick BEST candidate (not first)
    candidates.sort(key=lambda x: x[1], reverse=True)

    best_line, best_score = candidates[0]

    # 🔥 RELATIVE CONFIDENCE (NO HARDCODING)
    if len(candidates) > 1:
        second_score = candidates[1][1]
    else:
        second_score = 0

    # Reject if not clearly better
    if best_score <= second_score:
        print("[NAV] ❌ No clear winner → fallback")
        return ""

    if best_score < 3:
        print("[NAV] ⚠️ Weak match → fallback")
        return ""

    return best_line


def _positional_extract(question: str, retrieved_texts: list) -> str:
    """Extract Nth item from a list. Generic."""
    numbers = _extract_numbers(question)
    if not numbers:
        return ""
    try:
        idx = int(numbers[0]) - 1
    except ValueError:
        return ""
    if idx < 0:
        return ""

    best_chunk, best_count = "", 0
    for chunk in retrieved_texts:
        lines       = [l.strip() for l in chunk.split("\n") if l.strip()]
        short_lines = [l for l in lines if len(l.split()) <= 12]
        if len(short_lines) > best_count:
            best_count = len(short_lines)
            best_chunk = chunk

    if not best_chunk:
        return ""

    lines       = [l.strip() for l in best_chunk.split("\n") if l.strip()]

    # Numbered list ("1. ...", "2) ..."): use the list's own numbering, so a
    # heading line above the list is not counted as item 1.
    numbered = {}
    for l in lines:
        m = re.match(r'^(\d+)[\.\)]\s*(.+)', l)
        if m:
            numbered.setdefault(int(m.group(1)), m.group(2).strip())
    if numbered:
        return numbered.get(idx + 1, "")

    short_lines = [l for l in lines if len(l.split()) <= 12]
    if idx < len(short_lines):
        return re.sub(r'^\s*\d+[\.\)]\s*', '', short_lines[idx]).strip()
    return ""


# ============================================================
# LANGGRAPH NODES
# ============================================================

def node_extract(state: DocState) -> DocState:
    extract_start    = time.time()
    with timing.phase("extraction"):
        text, page_count = extract_pdf_parallel(state["pdf_path"])
    extract_time     = time.time() - extract_start
    state["extracted_text"] = text
    state["page_count"]     = page_count
    state["char_count"]     = len(text)
    state["metrics"]["extraction_time_sec"]  = round(extract_time, 2)
    state["metrics"]["pages_processed"]      = page_count
    state["metrics"]["characters_processed"] = len(text)
    state["metrics"]["words_processed"]      = len(text.split())
    return state


def node_chunk(state: DocState) -> DocState:
    text = state["extracted_text"]
    state["query_type"] = "QA"
    question = state.get("question", "").strip().lower()
    # Summary only when the user asks for a summary / overview of the document
    # ("Give the default model name" is a question, with or without "?")
    if is_summary_request(question):
        state["query_type"] = "FULL_SUMMARY"
        print("[Router] Whole-document / summary request → summary path")

    with timing.phase("chunking"):
        summary_chunks, rag_chunks = semantic_chunk(text)

    # FIX 4 — normalize all chunks after chunking
    # Converts unicode symbols so retrieval doesn't fail on symbol mismatches
    rag_chunks     = [normalize_text(c) for c in rag_chunks]
    summary_chunks = [normalize_text(c) for c in summary_chunks]

    state["summary_chunks"] = summary_chunks
    state["chunks"]         = rag_chunks

    state["metrics"]["summary_chunks"] = len(summary_chunks)
    state["metrics"]["chunks_created"] = len(rag_chunks)
    state["metrics"]["query_type"]     = state["query_type"]
    print(f"[Chunk] {len(summary_chunks)} summary chunks | {len(rag_chunks)} RAG chunks")
    return state


def _summary_disk_path(pdf_hash: str) -> str:
    """Summaries survive restarts. The key includes the summary settings and
    prompts, so changing either makes a new summary instead of reusing an old one."""
    setup = "|".join(str(x) for x in (
        _cfg.OLLAMA_MODEL, _cfg.SUMMARY_CHUNK_SIZE, _cfg.SUMMARY_SINGLE_PASS_CHARS,
        _cfg.RAPTOR_BATCH_CHARS, _cfg.MAX_OUT_SUMMARY, _cfg.MAX_OUT_SUMMARY_PARTIAL,
        DOC_SUMMARY_PROMPT, SECTION_SUMMARY_PROMPT, MERGE_PROMPT))
    tag = hashlib.md5(setup.encode()).hexdigest()[:8]
    return os.path.join(_cfg.CACHE_DIR, "summaries", f"{pdf_hash}_{tag}.json")


def node_summarize(state: DocState) -> DocState:
    with timing.phase("pdf hash"):
        pdf_hash  = get_pdf_hash(state["pdf_path"])
    cache_key = pdf_hash  # ❌ removed doc_type dependency

    # ── Cache check (memory, then disk) ──────────────────────
    disk_path = _summary_disk_path(pdf_hash)
    if cache_key not in _summary_cache and os.path.exists(disk_path):
        try:
            with open(disk_path, encoding="utf-8") as f:
                _summary_cache[cache_key] = json.load(f)
            print(f"[Summary] ✅ Loaded from disk: {disk_path}")
        except Exception as e:
            print(f"[Summary] ⚠️ Disk cache unreadable ({e}) → regenerating")
    if cache_key in _summary_cache:
        cached = _summary_cache[cache_key]
        print("[Summary] ✅ Cache hit")
        emit_event(
            state.get("request_id", ""),
            "agent_action",
            "⚡ Summary loaded from cache instantly!"
        )
        state["answer"] = cached["summary"]
        state["metrics"].update(cached["metrics"])
        state["metrics"].update(type="summary", route="summary", model_used="llama_summary",
                                llm_calls=0, accept_reason="summary cache hit")
        return state

    # ── Generate summary ─────────────────────────────────────
    summary_start = time.time()
    raptor_summarize._request_id = state.get("request_id", "")

    # ❌ removed doc_type argument
    with timing.phase("summary map+reduce (incl. LLM)"):
        summary, map_time, reduce_time = raptor_summarize(
            state["summary_chunks"],   # ← was state["chunks"], must be summary_chunks
            state.get("doc_type", "general")
        )
    summary_time = time.time() - summary_start
    # Drop the model's lead-in line ("Here are the key points ... :")
    summary = re.sub(r'^\s*(here\s+(is|are)|below\s+(is|are))\b[^\n]*:\s*\n+', '',
                     summary, count=1, flags=re.IGNORECASE)

    # ── Store result ─────────────────────────────────────────
    state["answer"] = summary

    metrics_snapshot = {
        "summary_time_sec":     round(summary_time, 2),
        "summary_length_words": len(summary.split()),
        "parallel_workers":     min(MAX_WORKERS, len(state["summary_chunks"])),
        "map_time_sec":         round(map_time, 2),
        "reduce_time_sec":      round(reduce_time, 2),
        "llm_calls":            getattr(raptor_summarize, "_last_calls", 0),
        "route":                "summary",
        "model_used":           "llama_summary",
        "accept_reason":        "summary path (no evidence check)",
    }

    state["metrics"].update(metrics_snapshot)
    state["metrics"]["type"] = "summary"
    print(f"[Route] summary | llm_calls={metrics_snapshot['llm_calls']}")

    # ── Cache result ─────────────────────────────────────────
    _summary_cache[cache_key] = {
        "summary": summary,
        "metrics": metrics_snapshot
    }
    try:
        os.makedirs(os.path.dirname(disk_path), exist_ok=True)
        with open(disk_path, "w", encoding="utf-8") as f:
            json.dump(_summary_cache[cache_key], f, ensure_ascii=False)
    except Exception as e:
        print(f"[Summary] ⚠️ Could not save to disk: {e}")

    print(f"[Summary] Done ({len(summary.split())} words)")
    return state

def _retrieve_for(question, faiss_index, all_chunks, keep, protect_k):
    """Steps 1–3 for ONE (sub-)question: hybrid retrieval, rerank, exact-match
    protection, recall@k + semantic safety net.
    Returns (retrieved docs, top reranker score, recall %)."""
    # ── STEP 1: RETRIEVE ─────────────────────────────────────
    with timing.phase("retrieval (hybrid)"):
        retrieved = multi_query_retrieve(
            question, faiss_index,
            k=RETRIEVE_K,
            all_chunks=all_chunks,
            query_type="FACTUAL_QA"
        )
    _t_rerank = time.time()


   
    # 🔥 STEP 2 — RERANK + SAFE FALLBACK

    # Keep the pre-rerank candidate pool and its CrossEncoder scores
    # (aligned by index) for the semantic safety net in STEP 3.
    # Rerank for ORDER only (no margin pruning, no "-5 → drop all"): the
    # evidence loop's quote verification decides what counts as evidence.
    candidates = retrieved
    retrieved, reranker_top, rerank_scores = rerank_docs(
        question, candidates, top_k=keep, apply_pruning=False
    )
    if not retrieved and rerank_scores:
        order = sorted(range(len(candidates)), key=lambda i: rerank_scores[i], reverse=True)
        retrieved = [candidates[i] for i in order[:keep]]

    retrieved = protect_exact_matches(
        question, retrieved, all_chunks, top_k=protect_k
    )

    # 🔥 FIX 1 — fallback must replace retrieved (NOT just texts)
    if not retrieved or len(retrieved) < MIN_RETRIEVED_CHUNKS:
        print("[QA] ⚠️ Reranker too aggressive → fallback to initial chunks")
        retrieved = all_chunks[:FACTUAL_TOP_K]

    timing.add_phase("rerank + exact-match protect", time.time() - _t_rerank)
    _t_metrics = time.time()

    # 🔥 FIX 2 — safe conversion
    retrieved_texts = [
        d.page_content if hasattr(d, "page_content") else str(d)
        for d in retrieved
    ]
    if reranker_top < RERANKER_REJECT_BELOW:
        print("[Guard] ⚠️ Weak reranker score — continuing")

    # ── STEP 3: SEMANTIC SAFETY NET (recall@k decides it) ─────
    recall_score      = compute_recall_at_k(
        question, retrieved, all_chunks, k=len(retrieved)
    )

    if recall_score < RECALL_SAFETY_NET_BELOW:
        recovered = _semantic_safety_net(question, candidates, rerank_scores, retrieved)
        if recovered:
            print(f"[SafetyNet] recall={recall_score:.1f}% → appending "
                  f"{len(recovered)} dropped semantic candidate(s)")
            retrieved = list(retrieved) + recovered
            retrieved_texts = [
                d.page_content if hasattr(d, "page_content") else str(d)
                for d in retrieved
            ]
            # The evidence set changed → recalculate recall for the final set.
            recall_score      = compute_recall_at_k(
                question, retrieved, all_chunks, k=len(retrieved)
            )
            print(f"[SafetyNet] recall recalculated → {recall_score:.1f}%")

    timing.add_phase("recall@k + safety net", time.time() - _t_metrics)
    return retrieved, reranker_top, recall_score


def node_qa(state: DocState) -> DocState:
    qa_start_t = time.time()
    question   = state["question"]
    request_id = state.get("request_id", "")
    all_chunks = state["chunks"]

    # FIX 4 — normalize question the same way chunks were normalized
    question = normalize_text(question)
    numeric_intent = "NONE"   # 🔥 DEFAULT FIX (MANDATORY)
    # Raw strings for navigational scanning — must NOT be cleaned
    all_raw = [
        d if isinstance(d, str) else d.page_content
        for d in all_chunks
    ]

    with timing.phase("pdf hash"):
        pdf_hash    = get_pdf_hash(state["pdf_path"])
    with timing.phase("faiss index"):
        faiss_index = build_faiss_index(all_chunks, pdf_hash)

    print(f"[QA] START | {len(all_chunks)} chunks")

    recall_score      = 0.0
    retrieval_score   = 0.0
    context_precision = 0.0
    grounding         = 0.0
    llm_calls         = 0
    model_used        = "llama"
    confidence        = 0.0
    decision_type     = "accepted"
    retrieved         = []
    retrieved_texts   = []
    answer            = ""

    want_metrics = bool(state.get("want_metrics"))

    # ── STEP 0: SPLIT a compound question ("What is X, and what is Y?") so each
    #    part gets its own search; one question → no LLM call, same path as before
    with timing.phase("question split"):
        parts, split_calls = split_question(question)

    # ── STEPS 1–3: RETRIEVE → RERANK → SAFETY NET, once per part ──
    if len(parts) == 1:
        retrieved, reranker_top, recall_score = _retrieve_for(
            question, faiss_index, all_chunks, EVIDENCE_TOP_CHUNKS, FACTUAL_TOP_K)
    else:
        retrieved, seen, tops, recalls = [], set(), [], []
        for i, part in enumerate(parts, 1):
            docs, top, rec = _retrieve_for(part, faiss_index, all_chunks,
                                           EVIDENCE_PART_CHUNKS, EVIDENCE_PART_CHUNKS)
            tops.append(top); recalls.append(rec)
            new = [d for d in docs if _chunk_fp(d) not in seen]
            seen.update(_chunk_fp(d) for d in new)
            retrieved += new
            print(f"[Split] P{i} {part!r} → {len(docs)} passages ({len(new)} new) | recall={rec:.0f}%")
        reranker_top, recall_score = max(tops), min(recalls)
    retrieved_texts = [d.page_content if hasattr(d, "page_content") else str(d) for d in retrieved]

    # ── STEP 4: EVIDENCE LOOP — one path for every non-summary question ──
    # (replaces the numeric shortcuts, direct, multipart and ReAct paths and
    #  the recall / word-overlap trust gates; those scores are logged only)
    print(f"[Route] evidence_loop | {len(retrieved)} reranked chunks in")
    with timing.phase("evidence agent (incl. LLM)"):
        res = evidence_agent(question, faiss_index, all_chunks, retrieved, request_id,
                             parts=parts if len(parts) > 1 else None)
    res["llm_calls"] += split_calls
    res["question_parts"] = parts
    llm_calls = res["llm_calls"]

    if res["status"] == "llm_error":
        print(f"[QA] ❌ LLM unavailable: {res['answer']}")
        state["answer"] = LLM_UNAVAILABLE
        _write_metrics(state, "llm_error", "llm_error", 0.0, 0.0, retrieval_score,
                       context_precision, recall_score, llm_calls, retrieved,
                       time.time() - qa_start_t)
        _write_trace(state, res)
        return state

    # Scores on the final evidence set — for logging and the UI only
    _t_final = time.time()
    final_texts       = res["evidence"]
    answer            = res["answer"]
    supported         = res["status"] in ("supported", "partial")
    if want_metrics:
        retrieval_score   = compute_retrieval_score(question, final_texts)
        context_precision = compute_context_precision(question, final_texts)
        recall_score      = compute_recall_at_k(question, final_texts, all_chunks, k=len(final_texts))
        grounding         = compute_answer_grounding(answer, final_texts, question)
        confidence        = (compute_confidence(reranker_top, recall_score, answer, final_texts)
                             if supported else 0.0)
    decision_type     = {"supported": "accepted", "partial": "partial"}.get(res["status"], "not_found")
    timing.add_phase("evaluation metrics" + ("" if want_metrics else " (skipped)"),
                     time.time() - _t_final)
    n_parts           = len(res["parts"]) + len(res["missing"])
    state["query_type"] = "MULTIPART_QA" if n_parts > 1 else "FACTUAL_QA"
    qa_time = time.time() - qa_start_t

    print(f"[QA] Done in {qa_time:.1f}s | route=evidence_loop | decision={decision_type} | "
          f"reason={res['reason']} | llm_calls={llm_calls} | grounding={grounding:.1f}% | "
          f"recall={recall_score:.1f}% (logged only)")

    state["answer"] = answer.strip() or NOT_PRESENT
    _write_metrics(state, "evidence_agent", decision_type, grounding, confidence,
                   retrieval_score, context_precision, recall_score, llm_calls,
                   final_texts, qa_time)
    _write_trace(state, res)
    return state


def _write_trace(state, res):
    """Route + evidence trace for logs, the API and evaluation."""
    m = state.setdefault("metrics", {})
    m["route"]           = "evidence_loop"
    m["accept_reason"]   = res["reason"]
    m["agent_steps"]     = res["steps"]
    m["search_queries"]  = res["queries"]
    m["evidence_chunks"] = res["evidence_ids"]
    m["supported_parts"] = [{"question": p["question"], "answer": p["answer"],
                             "quote": p["quote"], "chunk": p["chunk"]} for p in res["parts"]]
    m["missing_parts"]   = res["missing"]
    m["question_parts"]  = res.get("question_parts", [])


def node_validate(state: DocState) -> DocState:
    answer = state["answer"]
    retry  = state.get("retry_count", 0)

    # ── Retry for empty/very weak answers ────────────────────
    if len(answer.strip()) < 3 and retry < 2:
        state["retry_count"] = retry + 1
        state["answer"]      = ""
        return state

    total_time    = time.time() - state["start_time"]
    output_words  = len(answer.split())
    output_tokens = output_words * 1.3

    extract_time  = state["metrics"].get("extraction_time_sec", 0)
    llm_time      = max(total_time - extract_time, 1)
    tps           = round(output_tokens / llm_time, 2) if llm_time > 0 else 0

    m = state["metrics"]

    # ── Core metrics ─────────────────────────────────────────
    m["response_time_sec"]    = round(total_time, 2)
    m["extraction_time_sec"]  = m.get("extraction_time_sec", 0)
    m["pages_processed"]      = state.get("page_count", 0)
    m["characters_processed"] = state.get("char_count", 0)
    m["words_processed"]      = len(state.get("extracted_text", "").split())

    # ── Type-specific metrics ────────────────────────────────
    if m.get("type") == "summary":
        m["summary_time_sec"]     = m.get("summary_time_sec", 0)
        m["summary_length_words"] = len(answer.split())

    if m.get("type") == "qa":
        m["qa_time_sec"]      = m.get("qa_time_sec", 0)
        m["confidence_score"] = m.get("confidence_score", 0)

    # ── Performance ──────────────────────────────────────────
    m["ttft_sec"]        = round(total_time, 2)
    m["e2e_latency_sec"] = round(total_time, 2)
    m["tps"]             = tps

    # ❌ REMOVED doc_type (no longer used anywhere)
    # m["doc_type"] = state.get("doc_type", "general")

    # ── Context info ─────────────────────────────────────────
    m["query_type"]     = state.get("query_type", "")
    m["chunks_created"] = m.get("chunks_created", 0)
    m["retry_count"]    = retry

    # ── Model + retrieval metrics ────────────────────────────
    m["model_used"]        = m.get("model_used", "unknown")
    m["llm_calls"]         = m.get("llm_calls", 0)
    m["retrieval_score"]   = m.get("retrieval_score", 0)
    m["context_precision"] = m.get("context_precision", 0)
    m["answer_grounding"]  = m.get("answer_grounding", 0)
    m["recall_at_k"]       = m.get("recall_at_k", 0)

    # ── Summary-specific ─────────────────────────────────────
    if m.get("type") == "summary":
        m["parallel_workers"] = m.get("parallel_workers", 0)
        m["map_time_sec"]     = round(m.get("map_time_sec", 0), 2)
        m["reduce_time_sec"]  = round(m.get("reduce_time_sec", 0), 2)

    # ── QA-specific ──────────────────────────────────────────
    if m.get("type") == "qa":
        m["chunks_retrieved"] = m.get("chunks_retrieved", 0)
        m["decision_type"]    = m.get("decision_type", "accepted")
        m["confidence_raw"]   = m.get("confidence_raw", 0.0)

    state["metrics"] = m
    return state


def _write_metrics(state, model_used, decision_type, grounding,
                   confidence, retrieval_score, context_precision,
                   recall_score, llm_calls, retrieved, qa_time):
    m = state.setdefault("metrics", {})
    m["qa_time_sec"]       = round(qa_time, 2)
    m["confidence_score"]  = round(confidence * 100, 2)
    m["retrieval_score"]   = retrieval_score
    m["context_precision"] = context_precision
    m["answer_grounding"]  = grounding
    m["recall_at_k"]       = recall_score
    m["llm_calls"]         = llm_calls
    m["model_used"]        = model_used
    m["chunks_retrieved"]  = len(retrieved)
    m["type"]              = "qa"
    m["decision_type"]     = decision_type
    m["confidence_raw"]    = round(confidence, 4)
