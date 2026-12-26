import re
from docmind_rag.utils.helpers import _get_dynamic_stopwords

# ============================================================
# FIX 4 — Text normalization
# Converts unicode symbols to ASCII equivalents so retrieval
# doesn't silently fail on symbol mismatches between question
# and document text. Applied to both chunks and question.
# Generic — no hardcoded domain terms.
# ============================================================

_UNICODE_MAP = {
    '\u2265': '>=',   # ≥
    '\u2264': '<=',   # ≤
    '\u2260': '!=',   # ≠
    '\u2248': '~=',   # ≈
    '\u00b1': '+-',   # ±
    '\u00d7': 'x',    # ×
    '\u00f7': '/',    # ÷
    '\u2192': '->',   # →
    '\u2190': '<-',   # ←
    '\u2014': '-',    # —
    '\u2013': '-',    # –
    '\u2019': "'",    # '
    '\u2018': "'",    # '
    '\u201c': '"',    # "
    '\u201d': '"',    # "
    '\u2022': '-',    # •
    '\u00e9': 'e',    # é
    '\u00e8': 'e',    # è
    '\u00ea': 'e',    # ê
    '\u00e0': 'a',    # à
    '\u00e2': 'a',    # â
    '\u00fc': 'u',    # ü
    '\u00f6': 'o',    # ö
    '\u00e4': 'a',    # ä
    '\u00df': 'ss',   # ß
    '\u00b0': ' deg', # °
    '\u03b1': 'alpha',
    '\u03b2': 'beta',
    '\u03b3': 'gamma',
    '\u03c3': 'sigma',
    '\u03bc': 'mu',
    '\u03c0': 'pi',
}


def normalize_text(text: str) -> str:
    """
    Normalize unicode symbols to ASCII-friendly equivalents.
    Applied to both chunks (in node_chunk) and questions (in node_qa).
    Prevents silent retrieval mismatches when document uses special characters.
    """
    if not text:
        return text
    for char, replacement in _UNICODE_MAP.items():
        text = text.replace(char, replacement)
    # Collapse multiple spaces created by replacements
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text


# ============================================================
# TEXT UTILITIES
# ============================================================

def reorder_by_question(question: str, chunks: list) -> list:
    """
    Reorder chunks by relevance to question using keyword overlap.
    Gives bonus when a number from the question appears in the
    first line of a chunk (structural signal for navigational queries).
    """
    if not chunks:
        return chunks

    stopwords    = _get_dynamic_stopwords()
    q_words      = set(w.lower() for w in question.split()
                       if w.lower() not in stopwords and len(w) > 2)
    q_numbers    = set(re.findall(r'\b\d+\b', question))

    def score(chunk: str) -> int:
        chunk_lower  = chunk.lower()
        kw_score     = sum(1 for w in q_words if w in chunk_lower)
        num_score    = sum(3 for n in q_numbers
                          if re.search(rf'\b{re.escape(n)}\b', chunk_lower))

        first_line = chunk.strip().split('\n')[0].lower() if chunk.strip() else ""
        first_line_num_bonus = sum(
            5 for n in q_numbers
            if re.search(rf'\b{re.escape(n)}\b', first_line)
        )

        total          = kw_score + num_score + first_line_num_bonus
        repeated_spans = _count_repeated_spans(chunk)
        return total - repeated_spans

    scored = sorted(chunks, key=score, reverse=True)

    top_score = score(scored[0]) if scored else 0
    if top_score > 0:
        print(f"[Reorder] top chunk score={top_score} | "
              f"numbers={list(q_numbers)} | "
              f"keywords={list(q_words)[:4]}")
    return scored


def _count_repeated_spans(chunk: str, min_len: int = 4) -> int:
    words  = chunk.lower().split()
    seen   = {}
    repeat = 0
    for i in range(len(words) - min_len + 1):
        span = " ".join(words[i:i + min_len])
        if span in seen:
            repeat += 1
            if repeat == 1:
                print(f"[Reorder] Tiebreaker applied — repeated span: '{span}'")
        seen[span] = i
    return repeat


def extract_numeric_answer(question: str, chunks: list) -> str:
    """
    Regex-based numeric answer extraction (used as a cross-check of LLM answers).
    Finds a number in a sentence that matches the question keywords.
    Numbers already in the question (e.g. a year) are skipped — they are
    not the answer. Generic — no hardcoding.
    """
    stopwords = _get_dynamic_stopwords()
    q_numbers = set(re.findall(r'\d+(?:[.,]\d+)?', question))
    keywords  = [w.lower() for w in question.split()
                 if len(w) > 3 and w.lower() not in stopwords]

    for chunk in chunks:
        sentences = re.split(r'(?<=[.!?\n])', chunk)
        for sent in sentences:
            sent_lower = sent.lower()
            kw_hits    = sum(1 for kw in keywords if kw in sent_lower)
            if kw_hits >= 2:
                numbers = re.findall(
                    r'\b\d+(?:[.,]\d+)?(?:\s*%|\s*percent)?\b', sent
                )
                numbers = [n for n in numbers
                           if re.match(r'\d+(?:[.,]\d+)?', n).group() not in q_numbers]
                if numbers:
                    return numbers[0]
    return ""


# Questions about the WHOLE document ("What is this paper about?") need the
# summary path: retrieval + word-overlap grounding can't support an overview.
# Anchored patterns, so "What does the paper say about X?" stays factual.
_DOC = r'(document|doc|pdf|paper|report|file|article|text|book|chapter|thesis|study)'
_WHOLE_DOC_PATTERNS = [
    rf'^what(\'s| is| are)\s+(this|the)\s+{_DOC}\s+(all\s+)?(about|on)\s*\??$',
    rf'^what\s+(does|do)\s+(this|the)\s+{_DOC}\s+'
    rf'(cover|discuss|describe|explain|present|talk\s+about|deal\s+with)\s*\??$',
    rf'^(what\s+(is|are)\s+)?(the\s+)?(main|central|key|overall)\s+'
    rf'(topic|idea|theme|point|purpose|focus|contribution|finding)s?\s+of\s+(this|the)\s+{_DOC}\s*\??$',
    rf'^(what\s+is\s+|give\s+(me\s+)?|provide\s+)?(an?\s+|the\s+)?(overview|gist|summary)\s+'
    rf'of\s+(this|the)\s+{_DOC}\s*\??$',
    r'^(tl;?dr|overview|summary)\s*\??$',
]


def is_whole_document_question(question: str) -> bool:
    q = " ".join(question.strip().lower().split())
    return any(re.match(p, q) for p in _WHOLE_DOC_PATTERNS)


_SUMMARY_NOUN = r'(summary|summari[sz]ation|overview|gist|synopsis|recap|tl;?dr)'
_SUMMARY_REQUEST_PATTERNS = [
    # "summarize ...", "can you summarise the paper", "please summarize it"
    r'^((can|could|would|will)\s+you\s+|please\s+)?summari[sz]e\b',
    # "give / provide / write / create / generate / show (me) (a) (short) summary|overview ..."
    rf'^((can|could|would|will)\s+you\s+|please\s+)?(give|provide|write|create|generate|show|make|produce)'
    rf'\s+(me\s+|us\s+)?(an?\s+|the\s+)?((short|brief|quick|detailed|full|high[- ]level|overall)\s+)?'
    rf'{_SUMMARY_NOUN}\b',
    # "summary of the pdf", "an overview of this paper please"
    rf'\b{_SUMMARY_NOUN}\s+(of|about|for|on)\s+(this|the|that)\s+{_DOC}\b',
]


def is_summary_request(question: str) -> bool:
    """True only when the user asks for a summary / overview of the document."""
    q = " ".join(question.strip().lower().split())
    return is_whole_document_question(q) or any(re.search(p, q) for p in _SUMMARY_REQUEST_PATTERNS)


def classify_from_context(question: str, chunks: list) -> str:
    """
    Determine answer type from retrieved chunks + question structure.
    NAVIGATIONAL and POSITIONAL are handled upstream in node_qa before
    this function is called.

    Returns one of: FULL_SUMMARY | MULTIPART_QA | FACTUAL_QA | VERIFICATION_QA
    """
    q_low = question.strip().lower()
    words = q_low.split()

    # Verification — polar question structure
    if re.match(
        r'^(is|was|were|does|did|can|should|would|could|has|have|had|are|do|will)\b',
        q_low
    ):
        return "VERIFICATION_QA"

    # Summary
    if (
        len(words) > 12 and "?" not in question
    ) or re.match(
        r'^(summarize|summarise|give\s+a|provide\s+a|generate\s+a|'
        r'write\s+a|create\s+a)\b', q_low
    ) or is_whole_document_question(question):
        return "FULL_SUMMARY"

    # List structure in chunks
    list_chunk_count = 0
    for chunk in chunks:
        lines   = chunk.strip().split("\n")
        numbered = sum(
            1 for line in lines
            if re.match(r'^\s*(\d+[\.\)]|[-•*])\s+\w', line.strip())
        )
        if numbered >= 2:
            list_chunk_count += 1

    stopwords     = _get_dynamic_stopwords()
    content_words = [w for w in words if len(w) > 3 and w not in stopwords]

    chunks_with_hits = sum(
        1 for chunk in chunks
        if sum(1 for w in content_words if w in chunk.lower()) >= 2
    )

    top_chunk_lines = chunks[0].strip().split("\n") if chunks else []
    short_answer_lines = [
        line for line in top_chunk_lines
        if 2 <= len(line.split()) <= 8
        and any(w in line.lower() for w in content_words)
    ]
    has_short_span = len(short_answer_lines) > 0

    if list_chunk_count >= 2:
        return "MULTIPART_QA"

    if chunks_with_hits >= 3 and not has_short_span:
        return "MULTIPART_QA"

    if chunks_with_hits <= 2 and has_short_span:
        return "FACTUAL_QA"

    return "FACTUAL_QA"
