import re
from difflib import SequenceMatcher

from docmind_rag.config.settings import (
    EVIDENCE_MAX_STEPS, EVIDENCE_TOP_CHUNKS, EVIDENCE_SHOWN_CHUNKS, EVIDENCE_CONTEXT_CHARS,
    EVIDENCE_SEARCH_K, EVIDENCE_NEW_SLOTS, REPEAT_QUERY_SIM,
    QUOTE_MIN_MATCH, QUOTE_MIN_CHARS, QUOTE_WINDOW_CHARS,
    MAX_OUT_EVIDENCE, MAX_OUT_ENTAILMENT, MAX_OUT_SPLIT, MAX_OUT_FIT, MAX_QUESTION_PARTS,
    reranker,
)
from docmind_rag.models.llm import call_llama_json
from docmind_rag.models.reranker import rerank_docs
from docmind_rag.services.retrieval import multi_query_retrieve, rewrite_query_fallback
from docmind_rag.core.prompts import EVIDENCE_PROMPT, ENTAILMENT_PROMPT, SPLIT_PROMPT, FIT_PROMPT
from docmind_rag.events.events import emit_event
from docmind_rag.utils.helpers import clean_chunk_text


# ============================================================
# RoBERTa QA — placeholder, not called yet.
# Kept on purpose: candidate fallback / cross-check (decision pending).
# The model itself is loaded in config/settings.py as `qa_pipeline`.
# ============================================================

def roberta_qa(question: str, chunks: list):
    """Placeholder — not called in current pipeline."""
    return "", 0.0


# ============================================================
# EVIDENCE LOOP — the agent for every non-summary question
# (replaces the separate direct, multipart and ReAct paths)
#
# Each round (max EVIDENCE_MAX_STEPS):
#   Reason: the LLM sees the question + numbered passages + earlier rounds and
#           returns JSON: action (answer|search), parts [{question, answer,
#           quote, chunk}], missing, query.
#   Verify: a part counts only if its quote really exists in a passage, the
#           answer's key tokens (numbers, identifiers) occur in or next to the
#           quote, and an LLM check says the quote supports the answer.
#   Act:    search → retrieve with the new query, rerank, merge, de-duplicate.
# Stops on: every part supported | repeated query | no new chunks | step limit.
# Result: the supported parts; unsupported parts are named as missing.
# ============================================================

NOT_PRESENT = "This information is not present in the document."
_FP_LEN = 120   # same fingerprint length retrieval uses to de-duplicate chunks
_WORD   = re.compile(r'\b\w{3,}\b')
_EMPTY_ANSWER = re.compile(
    r'^(n/?a|none|unknown|not (present|found|mentioned|available|stated|specified)\b.*|'
    r'(the )?(document|passages?|context) (does|do) not .*|no information.*)$', re.I)


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def _texts(docs) -> list:
    return [d if isinstance(d, str) else d.page_content for d in docs]


def _relevance(question: str, texts: list) -> list:
    """CrossEncoder score of each text against the ORIGINAL question."""
    if not texts:
        return []
    try:
        return [float(s) for s in reranker.predict([(question, t[:512]) for t in texts])]
    except Exception as e:
        print(f"[Evidence] ⚠️ Relevance scoring failed ({e}) → keeping retrieval order")
        return [0.0] * len(texts)


def _repeat_of(query: str, past: list):
    """The earlier query that `query` repeats (same or mostly the same words), else None."""
    words = set(_WORD.findall(query.lower()))
    for prev in past:
        if _norm(query) == _norm(prev):
            return prev
        prev_words = set(_WORD.findall(prev.lower()))
        if words and prev_words and \
                len(words & prev_words) / len(words | prev_words) >= REPEAT_QUERY_SIM:
            return prev
    return None


# ── Verification helpers ─────────────────────────────────────

def _locate_quote(quote: str, passages: dict):
    """Find `quote` in the passages. Returns (chunk_id, match_share, window_text);
    chunk_id is None when no passage matches at least QUOTE_MIN_MATCH of it.
    window_text = the matched region plus QUOTE_WINDOW_CHARS on each side."""
    q = _norm(quote).strip(' "\'`')
    if len(q) < QUOTE_MIN_CHARS:
        return None, 0.0, ""
    best = (None, 0.0, "")
    for cid, text in passages.items():
        for t in {_norm(text), _norm(clean_chunk_text(text))}:
            pos = t.find(q)
            if pos >= 0:
                lo = max(0, pos - QUOTE_WINDOW_CHARS)
                return cid, 1.0, t[lo:pos + len(q) + QUOTE_WINDOW_CHARS]
            # tolerate small copy differences: align on the longest common
            # block, then measure how much of the quote matches that region
            m = SequenceMatcher(None, q, t, autojunk=False).find_longest_match(0, len(q), 0, len(t))
            if m.size == 0:
                continue
            start  = max(0, m.b - m.a)
            region = t[max(0, start - 20): start + len(q) + 20]
            blocks = SequenceMatcher(None, q, region, autojunk=False).get_matching_blocks()
            share  = sum(b.size for b in blocks) / len(q)
            if share > best[1]:
                lo = max(0, start - QUOTE_WINDOW_CHARS)
                best = (cid, share, t[lo:start + len(q) + QUOTE_WINDOW_CHARS])
    if best[1] >= QUOTE_MIN_MATCH:
        return best
    return None, best[1], ""


def _key_tokens(answer: str) -> list:
    """Tokens an answer cannot invent: numbers and identifiers (with _ / - . :)."""
    out = []
    for tok in re.split(r'[\s,;()\[\]"\'`]+', answer):
        tok = tok.strip(".:").lower()
        if tok and (re.search(r'\d', tok) or re.search(r'\w[_/\-.:]\w', tok)):
            out.append(tok)
    return out


def _check_parts(parts: list, passages: dict):
    """Verify candidate parts against the gathered passages.
    Returns (verified, rejected, llm_calls); verified is None on an LLM error
    (rejected then holds the error text)."""
    verified, rejected, candidates = [], [], []
    for p in parts:
        ans = p["answer"]
        if not ans or _EMPTY_ANSWER.match(ans.strip()):
            rejected.append({**p, "reason": "no answer given"})
            continue
        if _is_variable_name(ans):
            rejected.append({**p, "reason": f"answer {ans.strip()!r} is only a variable name, not its value",
                             "retry_hint": f"The answer {ans.strip()!r} is a variable name. Give the value "
                                           "the document sets it to, and quote the line that sets it."})
            continue
        cid, share, window = _locate_quote(p["quote"], passages)
        if cid is None:
            rejected.append({**p, "reason": f"quote not found in passages (best match {share:.0%})"})
            continue
        missing_tokens = [t for t in _key_tokens(ans) if t not in window]
        if missing_tokens:
            rejected.append({**p, "reason": f"answer tokens {missing_tokens} not in or near the quote"})
            continue
        if _restates_question(p["question"], ans):
            rejected.append({**p, "reason": "answer repeats the question's words instead of "
                                            "naming what it asks for"})
            continue
        candidates.append({**p, "chunk": cid, "match": round(share, 3)})

    if not candidates:
        return verified, rejected, 0

    # Does the answer follow from the quote? One LLM call for all parts.
    items = "\n\n".join(
        f"Item {i+1}\nQUESTION: {c['question']}\nANSWER: {c['answer']}\nQUOTE: {c['quote']}"
        for i, c in enumerate(candidates))
    obj, raw = call_llama_json(ENTAILMENT_PROMPT.format(items=items),
                               label="entailment check", max_tokens=MAX_OUT_ENTAILMENT)
    if obj is None:
        return None, raw, 1
    flags = obj.get("supported")
    if flags is None:
        # reply cut off by the output cap: read the true/false values in order
        flags = re.findall(r'\b(true|false)\b', raw.lower())
    if not isinstance(flags, list):
        flags = [flags]
    supported = []
    for i, c in enumerate(candidates):
        if i < len(flags) and (flags[i] is True or str(flags[i]).lower() == "true"):
            supported.append(c)
        else:
            rejected.append({**c, "reason": "LLM check: quote does not support the answer"})

    # Does the answer give what the question asks for? Only for questions that
    # ask for specific things (which / what X / who / when / where / how many):
    # "Which algorithms…?" must name algorithms, not "Real-time Edge AI systems".
    named = [c for c in supported if _asks_for_names(c["question"])]
    if not named:
        return supported, rejected, 1
    fits, raw_fit = _fit_check(named)
    if fits is None:
        return None, raw_fit, 2
    for c in supported:
        if c in named and not fits[named.index(c)]:
            rejected.append({**c, "reason": "LLM check: the answer does not give what the question asks for"})
        else:
            verified.append(c)
    return verified, rejected, 2


# ── Does the answer fit the question? ────────────────────────

_NAME_QUESTION = re.compile(
    r'^\s*(?:(?:in|on|at|for|from|to|by|of|during)\s+)?'
    r'(which|who|whom|whose|when|where|how (many|much|long|old)\b|'
    r'what (?!(is|was|does|do|did|happens?|happened|causes?|caused|can|could|would|should|will|'
    r'if|makes?|means?)\b))', re.I)


def _asks_for_names(question: str) -> bool:
    """Questions answered by naming specific things (algorithms, a person, a year,
    a count…), as opposed to definitions or explanations ("what is", "why", "how")."""
    return bool(_NAME_QUESTION.match(question))


_NP_STOP = {"is", "are", "was", "were", "do", "does", "did", "can", "could", "has", "have", "had",
            "will", "would", "should", "used", "use", "uses", "make", "makes", "in", "of", "for",
            "on", "to", "by", "with", "from", "that", "which", "who"}


def _category_words(question: str) -> set:
    """Stems of the thing a name-type question asks for: "Which detection
    algorithms are real-time?" → {detec, algor}; "What are the three gates…?" → {three, gate}."""
    words = re.findall(r"[A-Za-z][\w-]*", question.lower())
    i = next((j for j, w in enumerate(words) if w in ("which", "what", "who", "whom", "whose")), None)
    if i is None:
        return set()
    rest = words[i + 1:]
    if rest and rest[0] in ("is", "are", "was", "were"):
        rest = rest[1:]
    np_words = []
    for w in rest:
        if w in _NP_STOP:
            break
        if w not in ("the", "a", "an", "kind", "type", "types", "kinds"):
            np_words.append(w)
    return {_stem(w) for w in np_words if len(w) >= 3}


def _restates_question(question: str, answer: str) -> bool:
    """For a name-type question: the answer mostly repeats the question's words
    AND never names the kind of thing asked for ("Which detection algorithms are
    real-time?" → "Real-time Edge AI systems": no algorithm named).
    "Which optimizer…?" → "The Adam optimizer" passes: it names the optimizer."""
    if not _asks_for_names(question):
        return False
    words = {_stem(w) for w in _content_words(answer)}
    q_words = {_stem(w) for w in _content_words(question)}
    if not words or len(words & q_words) / len(words) < 0.5:
        return False
    return not (words & _category_words(question))


def _fit_check(items: list):
    """One LLM call: for each item, does the answer give the kind of thing the
    question asks for? Returns ([bool per item], raw); (None, error) on an LLM
    error. A verdict the reply does not contain counts as a fit."""
    text = "\n\n".join(f"Item {i+1}\nQUESTION: {c['question']}\nANSWER: {c['answer']}"
                        for i, c in enumerate(items))
    obj, raw = call_llama_json(FIT_PROMPT.format(items=text), label="answer-fits-question check",
                               max_tokens=MAX_OUT_FIT)
    if obj is None:
        return None, raw
    rows = obj.get("items")
    if isinstance(rows, list):
        verdicts = [r.get("fits") if isinstance(r, dict) else None for r in rows]
    else:
        verdicts = [v == "true" for v in re.findall(r'"fits"\s*:\s*(true|false)', raw.lower())]
    out = []
    for i, c in enumerate(items):
        v = verdicts[i] if i < len(verdicts) else None
        fit = not (v is False or str(v).lower() == "false")
        row = rows[i] if isinstance(rows, list) and i < len(rows) and isinstance(rows[i], dict) else {}
        print(f"[Evidence] fit check: {c['question'][:50]!r} asks for {row.get('asks_for')!r}, "
              f"answer gives {row.get('answer_gives')!r} → {'fits' if fit else 'does NOT fit'}")
        out.append(fit)
    return out, raw


# ── Split a compound question before searching ───────────────

_COMPOUND = re.compile(
    r'(?:[,;]\s*(?:(?:and|or|also)\s+)?|\s(?:and|or|also)\s+)'        # a connector …
    r'(?:(?:in|on|at|for|to|by|from|of)\s+)?'                          # … optional preposition …
    r'(what|which|who|whom|whose|when|where|why|how)\b', re.I)          # … then a question word


def looks_compound(question: str) -> bool:
    """A second question word after "and", "," or ";" (or more than one "?")
    — only then is the LLM asked to split; single questions cost nothing."""
    q = question.strip()
    return q.count("?") > 1 or bool(_COMPOUND.search(q, 1))


def _rule_split(question: str) -> list:
    """Fallback split at "and/, <question word>" when the LLM split is unusable."""
    cuts = [m.start() for m in _COMPOUND.finditer(question, 1)]
    pieces, start = [], 0
    for c in cuts + [len(question)]:
        piece = re.sub(r'^[\s,;]*(and|or|also)?\s*', '', question[start:c], flags=re.I).strip(" ,;?")
        if len(piece.split()) >= 2:
            pieces.append(piece[0].upper() + piece[1:] + "?")
        start = c
    return pieces if len(pieces) >= 2 else [question]


def split_question(question: str):
    """Returns (parts, llm_calls). A compound question becomes standalone
    sub-questions (each mostly made of the user's own words), so every part
    gets its own search; anything else stays one question."""
    if not looks_compound(question):
        return [question], 0
    obj, raw = call_llama_json(SPLIT_PROMPT.format(question=question), label="question split",
                               max_tokens=MAX_OUT_SPLIT)
    found = obj.get("questions") if isinstance(obj, dict) else None
    parts = []
    for p in found if isinstance(found, list) else []:
        p = " ".join(str(p).split()).strip()
        if len(p) < 8 or _is_placeholder(p) or not _asked_by_user(p, question):
            continue
        p = p if p.endswith("?") else p + "?"
        if all(_norm(p) != _norm(x) for x in parts):
            parts.append(p)
    if len(parts) == 1 and isinstance(found, list) and len(found) == 1:
        print(f"[Split] LLM kept it as one question: {parts[0]!r}")
        return [question], 1
    if len(parts) < 2:
        parts = _rule_split(question)
        print(f"[Split] LLM split unusable ({' '.join(str(raw).split())[:120]}) → rule split {parts}")
    else:
        print(f"[Split] {question!r} → {parts}")
    return parts[:MAX_QUESTION_PARTS], 1


# $MODEL, ${MODEL}, ${1} — but not "$5" (usually a price, not a shell argument)
_VARIABLE_ONLY = re.compile(r'^\$(\{\s*[A-Za-z_][A-Za-z0-9_]*\s*\}|\{\s*\d+\s*\}|[A-Za-z_][A-Za-z0-9_]*)$')


def _is_variable_name(answer: str) -> bool:
    """True for an answer that is only a variable reference — $MODEL, ${MODEL},
    ${1} (quotes ignored) — the name of a value, never the value itself."""
    return bool(_VARIABLE_ONLY.match(str(answer).strip().strip('"\'`').strip()))


def _is_placeholder(text) -> bool:
    t = str(text).strip()
    return t.startswith("<") and t.endswith(">")


def _well_formed(obj: dict) -> bool:
    """Reply follows the format: has parts (or a flat answer) and no copied <placeholders>."""
    if not isinstance(obj.get("parts"), (list, dict)) and "answer" not in obj:
        return False
    parts = obj.get("parts") or []
    parts = [parts] if isinstance(parts, dict) else parts
    values = [obj.get("missing", ""), obj.get("query", "")] + \
             [v for p in parts if isinstance(p, dict) for v in p.values()]
    return not any(_is_placeholder(v) for v in values)


def _usable_query(query: str) -> bool:
    """A search needs at least two content words, or one specific token (number / identifier)."""
    if not query or _is_placeholder(query):
        return False
    words = [w for w in _WORD.findall(query.lower()) if w not in _GENERIC]
    return len(words) >= 2 or any(re.search(r'\d|\w[_/\-.]\w', w) for w in query.split())


_GENERIC = {"answer", "answers", "question", "information", "info", "details", "part",
            "parts", "missing", "the", "and", "what", "which", "empty", "none", "result"}


def _rerank_keep(query: str, docs: list, k: int) -> list:
    """Rerank for ordering only: no margin pruning and no 'score below -5 → drop
    everything' rule (code passages score very low but can hold the answer).
    The quote verification decides what counts as evidence."""
    if not docs:
        return []
    kept, _, scores = rerank_docs(query, docs, top_k=k, apply_pruning=False)
    if not kept and scores:
        order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
        kept = [docs[i] for i in order[:k]]
    return kept or docs[:k]


def _parse_parts(obj: dict, question: str) -> list:
    parts = obj.get("parts")
    if isinstance(parts, dict):
        parts = [parts]
    if not isinstance(parts, list) or not parts:
        # tolerate a flat reply {"answer": ..., "quote": ...}
        parts = [{"question": question, "answer": obj.get("answer", ""),
                  "quote": obj.get("quote", ""), "chunk": obj.get("chunk", "")}]
    clean = []
    for p in parts:
        if not isinstance(p, dict):
            continue
        field = lambda k, default="": "" if _is_placeholder(p.get(k, "")) else str(p.get(k) or default).strip()
        clean.append({
            "id":       field("id").upper(),
            "question": field("question", question) or question,
            "answer":   field("answer"),
            "quote":    field("quote"),
            "chunk":    field("chunk"),
        })
    return clean or [{"question": question, "answer": "", "quote": "", "chunk": ""}]


_QUESTION_FILLER = {"used", "use", "using", "was", "were", "are", "been", "has", "have", "had",
                    "does", "did", "how", "many", "much", "who", "when", "where", "why", "this",
                    "that", "these", "those", "with", "for", "from", "into", "about", "there",
                    "their", "its", "can", "could", "would", "should", "document", "pdf", "paper"}


def _content_words(text: str) -> set:
    return {w for w in _WORD.findall(text.lower()) if w not in _GENERIC and w not in _QUESTION_FILLER}


def _stem(word: str) -> str:
    """Crude stem: drop a plural s, keep 5 letters (gates/gate, datasets/dataset)."""
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word[:5]


def _asked_by_user(part_q: str, question: str) -> bool:
    """A part counts only if more than half of its content words come from the
    user's question (compared by stem, so dataset/datasets match). This drops
    parts the model invents, e.g. "What metrics are used for regression
    problems?" for a question about imbalanced classification."""
    words = {_stem(w) for w in _content_words(part_q)}
    q_words = {_stem(w) for w in _content_words(question)}
    if not words or not q_words:
        return True
    return len(words & q_words) / len(words) > 0.5


def _match_part(part: dict, plan: dict, question: str = ""):
    """Map a reply part to a plan id: its own valid id, else the plan part with
    the most shared words. None when nothing matches. With one plan part, a
    reply part counts as it unless it is about something the user did not ask
    (e.g. the prompt's example "Which dataset was used?")."""
    if part.get("id") in plan:
        return part["id"]
    if len(plan) == 1:
        only = next(iter(plan))
        q = part.get("question", "")
        if not q or _norm(q) == _norm(plan[only]) or _asked_by_user(q, question or plan[only]):
            return only
        return None
    same = [pid for pid, q in plan.items() if _norm(q) == _norm(part["question"])]
    if same:
        return same[0]
    # word overlap relative to both sizes (Jaccard): "Who coined the term AI?"
    # matches itself (4/4) rather than "In which year was the term AI coined?" (4/5)
    words = _content_words(part["question"])
    overlap = {}
    for pid, q in plan.items():
        qw = _content_words(q)
        overlap[pid] = len(words & qw) / len(words | qw) if words | qw else 0.0
    best = max(overlap, key=overlap.get)
    tied = list(overlap.values()).count(overlap[best]) > 1
    return best if overlap[best] > 0 and not tied else None


def _compose(verified: list, missing: list) -> str:
    if not verified:
        return NOT_PRESENT
    if len(verified) == 1 and not missing:
        return verified[0]["answer"]
    lines = [f"({i+1}) {p['answer']}" for i, p in enumerate(verified)]
    if missing:
        lines.append("Not found in the document: " + "; ".join(missing))
    return "\n".join(lines)


# ── The loop ─────────────────────────────────────────────────

def evidence_agent(question, faiss_index, all_chunks, initial_docs, request_id="", parts=None):
    """
    question     : the user's question
    initial_docs : reranked evidence from node_qa (Documents or strings); for a
                   split question, every part's own search results together
    parts        : sub-questions from split_question (None or one → the plan is
                   decided in round 1, as before)
    Returns a dict: answer, status (supported | partial | not_found | llm_error),
    parts, missing, steps, llm_calls, queries, evidence_ids, evidence, reason, raw
    """
    id_of = {}
    for i, t in enumerate(_texts(all_chunks)):
        id_of.setdefault(t[:_FP_LEN].strip(), f"C{i}")

    def chunk_id(text):
        fp = text[:_FP_LEN].strip()
        if fp not in id_of:
            id_of[fp] = f"X{len(id_of)}"
        return id_of[fp]

    # A split question has its parts fixed now; each passage is scored against
    # each part, so every part keeps its own best passages in view.
    split = bool(parts) and len(parts) > 1
    targets = ({f"P{i+1}": p for i, p in enumerate(parts)} if split else {"Q": question})
    evidence = {}                   # chunk id → text
    score = {t: {} for t in targets}  # target → chunk id → relevance
    latest = []                     # ids the most recent search added

    def merge(texts):
        new = []
        for t in texts:
            k = chunk_id(t)
            if k not in evidence:
                evidence[k] = t
                new.append(k)
        for tid, ttext in targets.items():
            for k, s in zip(new, _relevance(ttext, [evidence[k] for k in new])):
                score[tid][k] = s
        return new

    def shown_passages():
        pinned = latest[:EVIDENCE_NEW_SLOTS]
        ranked = {tid: sorted((k for k in evidence if k not in pinned),
                              key=lambda k: score[tid].get(k, 0.0), reverse=True)
                  for tid in targets}
        # one part: its ranking; several parts: take turns (P1's best, P2's best,
        # P1's 2nd, …) so one topic cannot push the other out of the context
        order = list(pinned)
        for row in zip(*(ranked[t] + [None] * len(evidence) for t in targets)):
            order += [k for k in row if k and k not in order]
        out, used = {}, 0
        for k in order:
            if len(out) >= EVIDENCE_SHOWN_CHUNKS:
                break
            text = clean_chunk_text(evidence[k])
            if out and used + len(text) > EVIDENCE_CONTEXT_CHARS:
                if split:
                    continue        # skip this one, a shorter passage of another part may fit
                break
            out[k] = text[:EVIDENCE_CONTEXT_CHARS]
            used += len(out[k])
        return out

    def result(answer, status, parts, missing, reason):
        return {"answer": answer, "status": status, "parts": parts, "missing": missing,
                "steps": steps, "llm_calls": llm_calls, "queries": queries,
                "evidence_ids": list(evidence), "evidence": list(evidence.values()),
                "reason": reason, "raw": raw}

    merge(_texts(initial_docs))
    steps, llm_calls, queries, history, raw = 0, 0, [], [], ""
    verified, missing_parts, reason = {}, [], "step limit reached"   # verified: plan id → part
    rewrites_used = False
    # Fixed before round 1: the splitter's sub-questions, or the user's exact
    # question. The model's rewording of a part is never used as the part.
    plan = dict(targets) if split else {"P1": question}

    def plan_text():
        if not plan:
            return ""
        rows = [f"{pid}: {q} [{'answered' if pid in verified else 'still missing'}]"
                for pid, q in plan.items()]
        return ("Parts of the question (fixed; reply with these parts and put the id in "
                "each part's \"id\" key):\n" + "\n".join(rows))

    print(f"[Evidence] START | {len(evidence)} passages | ids={list(evidence)} | parts={plan}")
    emit_event(request_id, "agent_start", f"🤖 Evidence agent | {len(evidence)} passages")

    for step in range(EVIDENCE_MAX_STEPS):
        steps = step + 1
        shown = shown_passages()
        prompt = EVIDENCE_PROMPT.format(
            question=question,
            passages="\n\n".join(f"[{k}]\n{t}" for k, t in shown.items()),
            history="\n".join(([plan_text()] if plan else []) + history) or "none")
        obj, raw = call_llama_json(prompt, label=f"evidence round {step + 1}",
                                   max_tokens=MAX_OUT_EVIDENCE)
        llm_calls += 1
        if obj is not None and not _well_formed(obj):
            # One repair attempt: small models sometimes answer in their own
            # JSON shape (e.g. {"model": "..."}) or copy the format text.
            print(f"[Evidence] ⚠️ Reply not in the required format → asking again | "
                  f"{' '.join(raw.split())[:200]}")
            obj, raw = call_llama_json(
                prompt + "\n\nYour previous reply did not use the required format:\n"
                f"{raw[:600]}\n\nReply again with ONE JSON object shaped exactly like the "
                "example, with a copied quote for every answer.",
                label="format repair",
                max_tokens=MAX_OUT_EVIDENCE)
            llm_calls += 1
        if obj is None:
            print(f"[Evidence] ❌ {raw}")
            if step == 0:            # the very first call failed → Ollama is really unavailable
                return result(raw, "llm_error", [], [], "llm_error")
            # a later reply was aborted (e.g. "token repeat limit reached"): keep
            # what earlier rounds verified instead of discarding the whole answer
            reason = f"LLM reply aborted in round {steps} ({raw[len('LLaMA error: '):][:80]})"
            break

        action = str(obj.get("action", "answer")).lower().strip()
        parts  = _parse_parts(obj, question)
        print(f"[Evidence] Round {steps} | shown={list(shown)} | action={action}")
        print(f"[Evidence] Raw: {' '.join(raw.split())[:400]}")

        # ── Parts are fixed (see plan above): every reply part is mapped to a
        #    plan id, so a reworded or omitted part never vanishes or doubles.
        for p in parts:
            p["id"] = _match_part(p, plan, question)
        for p in parts:
            if p["id"] is None:
                print(f"[Evidence] ignored part not in the plan: {p['question'][:60]!r}")
        parts = [p for p in parts if p["id"] and p["id"] not in verified]
        for p in parts:
            p["question"] = plan[p["id"]]   # check each answer against its own part

        # ── Verify every answer given (even when the LLM also wants to search).
        #    Quotes are checked against all gathered passages, not only those shown.
        good, bad, calls = _check_parts(parts, evidence)
        llm_calls += calls
        if good is None:
            # the evidence call of this round worked, so Ollama is up: this
            # round's answers stay unverified and the loop stops
            print(f"[Evidence] ❌ check aborted: {bad}")
            reason = f"answer check aborted in round {steps} ({str(bad)[len('LLaMA error: '):][:80]})"
            break
        for g in good:
            if g["id"] not in verified:                 # first verified answer per part wins
                verified[g["id"]] = {**g, "question": plan[g["id"]]}
                print(f"[Evidence] ✅ {g['id']} supported: {plan[g['id']][:60]!r} → "
                      f"{g['answer'][:80]!r} [{g['chunk']} match={g['match']:.0%}]")
        hints = []
        for b in bad:
            print(f"[Evidence] ❌ {b['id']} rejected: {b['answer'][:80]!r} | {b['reason']}")
            if b.get("retry_hint") and b["id"] not in verified:
                hints.append(f"Round {steps}: {b['id']} rejected — {b['retry_hint']}")
        history.extend(hints)
        missing_parts = [q for pid, q in plan.items() if pid not in verified]

        if verified and not missing_parts:
            reason = "all parts supported by verified quotes"
            break
        if step == EVIDENCE_MAX_STEPS - 1:
            reason = "step limit reached"
            break

        # ── Next search: the LLM's query, else what it says is missing,
        #    else (once) a rewrite of the unanswered part by the query rewriter
        past = queries + [question] + (list(plan.values()) if split else [])
        options = [str(obj.get("query") or "").strip(), str(obj.get("missing") or "").strip()]
        query = next((q for q in options if _usable_query(q) and _repeat_of(q, past) is None), "")
        if not query and not rewrites_used and not hints:
            rewrites_used = True
            target = missing_parts[0] if missing_parts else question
            llm_calls += 1
            options = rewrite_query_fallback(target)[1:]
            print(f"[Evidence] No usable query from the LLM → rewriter offered {options}")
            query = next((q for q in options if _usable_query(q) and _repeat_of(q, past) is None), "")
        if not query and hints:
            print("[Evidence] 🔁 no new search, but the rejected answer can be fixed → next round")
            continue
        if not query:
            tried = next((q for q in [str(obj.get("query") or "").strip()] if q), "")
            repeat = _repeat_of(tried, past) if tried else None
            reason = (f"repeated query ('{tried[:60]}' ≈ '{repeat[:60]}')" if repeat
                      else "no usable new search query")
            print(f"[Evidence] 🔁 {reason} → stop")
            break

        queries.append(query)
        emit_event(request_id, "agent_action", f"🔎 Searching: {query[:80]}")
        docs = multi_query_retrieve(query, faiss_index, k=EVIDENCE_SEARCH_K,
                                    all_chunks=all_chunks, queries=[query])
        docs = _rerank_keep(query, docs, EVIDENCE_TOP_CHUNKS)
        new = merge(_texts(docs))
        print(f"[Evidence] search {query[:60]!r} → {len(docs)} found | new ids={new}")
        if not new:
            if hints:   # the passages are fine, the answer was fixable: ask again
                print("[Evidence] 🔁 no new chunks, but the rejected answer can be fixed → next round")
                continue
            reason = "search returned no new chunks"
            break
        latest = new
        history.append(f"Round {steps}: searched \"{query}\" → new passages "
                       f"{', '.join(new)} (listed first).")

    good_parts = [verified[pid] for pid in (plan or {}) if pid in verified]
    status = ("supported" if good_parts and not missing_parts
              else "partial" if good_parts else "not_found")
    missing = missing_parts if good_parts else []
    print(f"[Evidence] DONE | status={status} | reason={reason} | steps={steps} | "
          f"llm_calls={llm_calls} | queries={queries}")
    emit_event(request_id, "agent_action",
               "✅ Answer supported by quotes" if status == "supported"
               else "⚠️ Only part of the question is supported" if status == "partial"
               else "⛔ No supported answer found")
    return result(_compose(good_parts, missing), status, good_parts, missing, reason)
