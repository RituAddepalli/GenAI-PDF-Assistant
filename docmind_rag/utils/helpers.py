import re
import hashlib


def clean_chunk_text(text: str) -> str:
    # Strip leading page markers: "349 --- —" or "70 ---"
    text = re.sub(r'^\s*\d+\s*[-—]+\s*[—-]?\s*', '', text, flags=re.MULTILINE)
    # Strip "Page N of M" patterns
    text = re.sub(r'\bpage\s+\d+\s*(of\s+\d+)?\b', '', text, flags=re.IGNORECASE)
    # Strip lone numbers on their own line
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)
    # Mark page boundaries with separator so LLM treats them as distinct items
    text = re.sub(r'\n{2,}', '\n---\n', text)
    # Collapse excess whitespace
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()


# ============================================================
# UTILITIES
# ============================================================

def get_pdf_hash(pdf_path: str) -> str:
    h = hashlib.md5()
    with open(pdf_path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def _get_dynamic_stopwords(chunks: list = None) -> set:
    """
    If chunks are provided, derive stopwords from the corpus:
    words appearing in >70% of chunks are document-level noise.
    Falls back to a minimal universal function-word set.
    """
    base = {
        "what", "which", "who", "where", "when", "why", "how",
        "is", "are", "was", "were", "be", "been", "the", "a", "an",
        "of", "in", "on", "at", "to", "for", "and", "or", "but",
        "this", "that", "it", "its", "do", "did", "does", "has",
        "have", "had", "will", "would", "could", "should", "with",
        "from", "by", "if", "not", "tell", "me", "give", "about",
    }
    if not chunks or len(chunks) < 5:
        return base

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        import numpy as np
        vec   = TfidfVectorizer(max_features=5000)
        X     = vec.fit_transform(chunks)
        words = vec.get_feature_names_out()
        doc_freq = np.diff(X.tocsc().indptr)
        threshold = 0.70 * len(chunks)
        corpus_stopwords = set(words[doc_freq >= threshold])
        return base | corpus_stopwords
    except Exception:
        return base


def clean_artifacts(text: str) -> str:
    if not text:
        return text

    # Priority 1: extract what follows the last "Input:" label
    if "Input:" in text:
        candidate = text.split("Input:")[-1].strip()
        if candidate and not candidate.lower().startswith(
                ("thought:", "action:", "input:")):
            return candidate.strip().strip('"').strip("'")

    # Priority 2: scan line by line for Input: and collect continuation
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("input:"):
            rest = line.split(":", 1)[-1].strip()
            for j in range(i + 1, len(lines)):
                next_line = lines[j].strip()
                if not next_line:
                    continue
                if next_line.lower().startswith(("thought:", "action:", "input:")):
                    break
                rest += " " + next_line
            return rest.strip().strip('"').strip("'")

    # Priority 3: strip known ReAct prefixes
    clean_lines = []
    skip_prefixes = ("thought:", "action:", "if answer", "if more",
                     "final_answer", "search_more", "not_found")
    for line in lines:
        if line.strip().lower().startswith(skip_prefixes):
            continue
        clean_lines.append(line)

    result = "\n".join(clean_lines).strip()

    # Priority 4: strip inline artifact keywords
    result = re.sub(
        r'(?i)^(final_answer|search_more|not_found)\s*[:\-—]?\s*',
        '', result
    ).strip()

    return result.strip().strip('"').strip("'")


def normalize_answer(answer: str) -> str:
    """Minimal normalization — strip whitespace and artifacts."""
    if not answer:
        return answer
    answer = answer.strip()
    answer = re.sub(r'\s{2,}', ' ', answer)
    return answer
