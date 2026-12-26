import torch
import pytesseract
from transformers import pipeline, logging
from sentence_transformers import CrossEncoder
from langchain_community.embeddings import HuggingFaceEmbeddings

logging.set_verbosity_error()

# ============================================================
# CONFIG
# ============================================================
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

OLLAMA_MODEL       = "llama3.2"
SUMMARY_CHUNK_SIZE = 10000
RAG_CHUNK_SIZE     = 1200
CHUNK_OVERLAP      = 200
MAX_WORKERS        = 6
RAPTOR_BATCH_CHARS = 15000
EMBED_MODEL        = "sentence-transformers/all-MiniLM-L6-v2"

# Reranker pruning: drop chunks more than this below the top score
RERANKER_PRUNE_MARGIN = 3.0

# Max chunks passed to LLM for factual QA (after pruning)
FACTUAL_TOP_K = 8

# ── Server / API ────────────────────────────────────────────
FLASK_PORT         = 5000
MAX_QUESTION_CHARS = 2000   # longer questions are rejected with 400

# ── Extraction / caching ───────────────────────────────────
OCR_DPI          = 300      # render resolution for scanned pages
FAISS_CACHE_SIZE = 3        # PDFs whose FAISS index is kept in memory
# On-disk cache (FAISS indexes, chunk embeddings, summaries), outside the repo
import os as _os
CACHE_DIR = _os.path.join(_os.environ.get("LOCALAPPDATA") or _os.path.expanduser("~"),
                          "DocMind", "cache")

# ── LLM ─────────────────────────────────────────────────────
# ONE context size for every call: Ollama reloads the model whenever num_ctx
# changes (measured 2.8–5.3 s per switch, and the prompt cache is lost).
LLM_NUM_CTX         = 8192  # Ollama context window for ALL calls
OLLAMA_KEEP_ALIVE   = "30m" # keep the model loaded between questions (Ollama default: 5m)
SUMMARY_TEMPERATURE = 0.7   # summaries only; QA always uses 0.0
MERGE_INPUT_CHARS   = 12000 # max chars of partial summaries sent to the merge step

# ── Output caps (num_predict). Without a cap the 3B model in JSON mode can
#    generate thousands of tokens in one call (measured: 5,700+ tokens, ~26 min
#    on CPU, for an entailment reply that needs ~10 tokens).
MAX_OUT_EVIDENCE    = 450   # one evidence round: parts with answers + quotes
MAX_OUT_ENTAILMENT  = 40    # {"supported": [true, false, ...]}
MAX_OUT_REWRITE     = 80    # two short search queries
MAX_OUT_SPLIT       = 120   # {"questions": [...]} for a compound question
MAX_OUT_FIT         = 160   # answer-fits-question check (≈35 tokens per item)
MAX_OUT_SUMMARY     = 700   # the final summary
MAX_OUT_SUMMARY_PARTIAL = 250  # each batch's partial summary (multi-batch documents only)
SUMMARY_SINGLE_PASS_CHARS = 16000 # key sentences up to this size (≈4k tokens) → ONE streamed LLM call

# ── Retrieval ───────────────────────────────────────────────
RETRIEVE_K           = 50   # candidates fetched before reranking
MIN_RETRIEVED_CHUNKS = 3    # fewer after reranking → fall back to first chunks
RECALL_SAFETY_NET_BELOW = 25  # recall % below which dropped semantic candidates are recovered
SAFETY_NET_MAX_CHUNKS   = 3   # max candidates the safety net may append

# ── Reranker ────────────────────────────────────────────────
RERANKER_REJECT_BELOW = -5.0  # top score below this → no relevant chunks
RERANKER_STRONG_SCORE = 2.0   # top score at/above this uses RERANKER_PRUNE_MARGIN
RERANKER_WEAK_MARGIN  = 1.0   # pruning margin when the top score is weaker
RERANKER_MIN_CHUNKS   = 5     # never prune below this many chunks

# ── Context sent to the LLM ─────────────────────────────────
LLM_CONTEXT_CHUNKS        = 8     # chunks joined into context (summary / multipart)
CONTEXT_CHARS             = 2500  # default context length (factual, agent, summary-QA)
MULTIPART_CONTEXT_CHARS   = 4000  # multipart answers need room for every list item
DIRECT_QA_CONTEXT_CHARS   = 2000  # direct (non-agent) answer path

# ── Routing: direct LLM vs ReAct agent ──────────────────────
DIRECT_QA_MAX_WORDS  = 10   # question at most this long ...
DIRECT_QA_MIN_RECALL = 60   # ... and recall at least this → direct answer

# ── ReAct agent ─────────────────────────────────────────────
REACT_MAX_STEPS          = 3
REACT_TOP_CHUNKS         = 7   # chunks shown to the agent per step
REACT_FINAL_CHUNKS       = 3   # chunks used for the final / retry answer
REACT_RETRY_MIN_RETRIEVAL = 30 # retrieval % above which a refusal is retried
REACT_SEARCH_K           = 12  # candidates fetched per agent search_more step
REACT_REPEAT_QUERY_SIM   = 0.8 # word overlap (Jaccard) at/above which a search counts as a repeat
REACT_NEW_EVIDENCE_SLOTS = 3   # context slots reserved for the latest search's relevant finds

# ── Evidence loop (one loop for every non-summary question) ─
EVIDENCE_MAX_STEPS     = 2     # LLM rounds; each round answers or searches (was 3). Stops early once every part is verified
EVIDENCE_TOP_CHUNKS    = 8     # passages gathered per retrieval (quotes are checked against all of them)
EVIDENCE_SHOWN_CHUNKS  = 6     # passages shown to the LLM per round (was 8). Measured on 6 hard
EVIDENCE_CONTEXT_CHARS = 7000  # questions: 8/10000 → 3/6, 6/7000 → 4/6, 5/5000 → 3/6 (fastest, but
                               # lost the "default model and shots" answer). Prompt ≈1.8k → ≈1.4k tokens
EVIDENCE_NUM_CTX       = LLM_NUM_CTX  # same context size as every other call
EVIDENCE_SEARCH_K      = 12    # candidates fetched per search
MAX_QUESTION_PARTS     = 4     # a compound question is split into at most this many parts
EVIDENCE_PART_CHUNKS   = 4     # reranked passages kept per part when each part is searched separately
EVIDENCE_NEW_SLOTS     = 3     # slots reserved for the latest search's new passages
REPEAT_QUERY_SIM       = 0.8   # word overlap (Jaccard) at/above which a search is a repeat
QUOTE_MIN_MATCH        = 0.90  # share of a quote that must match passage text
QUOTE_MIN_CHARS        = 6     # shorter quotes cannot support an answer
QUOTE_WINDOW_CHARS     = 300   # key answer tokens must occur in the quote or this close to it

# ── Verification extras ─────────────────────────────────────
USE_LLM_VERIFY           = True  # borderline answers get an LLM "is this supported?" check
NUMERIC_MISMATCH_PENALTY = 0.7   # confidence multiplier when the regex-found number
                                 # in the context disagrees with the answer (initial value — tune)

# ── Answer acceptance (grounding / recall are percentages) ──
FACTUAL_MIN_GROUNDING      = 50  # factual answers below this → "not present"
VERIFICATION_MIN_GROUNDING = 80  # long yes/no answers below this → rejected
TRUST_MIN_RECALL           = 25  # below → rejected (no reliable context)
TRUST_MIN_GROUNDING        = 40  # below → rejected (very weak grounding)
SHORT_ANSWER_MAX_WORDS     = 3   # answers this short need ...
SHORT_ANSWER_MIN_GROUNDING = 60  # ... at least this grounding
TRUST_ACCEPT_RECALL        = 50  # longer answers need recall ≥ this ...
TRUST_ACCEPT_GROUNDING     = 60  # ... and grounding ≥ this

# Confidence scoring weights (compute_confidence, for accepted answers)
CONF_WEIGHT_RERANKER = 0.5
CONF_WEIGHT_RECALL   = 0.3
CONF_WEIGHT_KEYWORD  = 0.2

device = 0 if torch.cuda.is_available() else -1

# RoBERTa extractive QA — kept loaded on purpose; candidate fallback/cross-check
# (decision pending, see roberta_qa in services/agent.py)
print("Loading RoBERTa QA model...")
qa_pipeline = pipeline("question-answering",
    model="deepset/roberta-base-squad2", device=device)
print("RoBERTa loaded!")

print("Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
print("Embeddings loaded!")

print("Loading cross-encoder reranker...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2",
                        device=device if device == 0 else "cpu")
print("Reranker loaded!")
