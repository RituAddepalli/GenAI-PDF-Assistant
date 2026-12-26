# SmartDoc AI

Ask questions about a PDF and get answers that are backed by a quote from the document, using a language model that runs on your own computer.

## Overview

**The problem.** If you ask a language model about a long PDF, it often gives an answer that sounds right but is not in the document. It may also mix up two questions asked at once, or reply with something vague instead of what you asked for.

**How SmartDoc handles it.**
- It finds the most relevant passages using three kinds of search, then a reranking model.
- The model must answer in a fixed format and copy the exact sentence that supports each answer.
- SmartDoc checks that the copied sentence really is in the document, that the answer's numbers and names appear in or next to it, and that the answer fits the question.
- If a check fails, it can search again. If nothing passes, it says "This information is not present in the document." instead of guessing.

Everything runs locally. The language model is llama3.2 (3B) served by [Ollama](https://ollama.com), so no API key is needed and the PDF never leaves your machine.

## Key features

- **Quote-checked answers.** Each answer is shown with the supporting quote highlighted. An answer is accepted only if its quote is found in the document (at least 90% match).
- **Two-part questions.** Questions like "What is overfitting, and what is data drift?" are split into separate questions. Each part is searched on its own and answered as (1) and (2).
- **Answer-fit check.** For "which / who / when / where / how many / what X" questions, an answer that only repeats the question's words is rejected. A short model check confirms that the answer gives the kind of thing asked for: "Which algorithms?" must get algorithm names.
- **Variable names rejected.** An answer that is only a variable name, such as `$MODEL`, is rejected. The model is asked for the actual value.
- **Hybrid search.** Combines meaning-based search (FAISS + MiniLM embeddings), exact keyword and number matching, and TF-IDF keyword search. A CrossEncoder model then reranks the results.
- **Document summaries.** Requests such as "Summarize this document" go to a separate summary path.
- **Scanned pages.** Pages with no text layer are read with Tesseract OCR.
- **Caching.** The search index and summaries are saved to disk, so they are reused after a restart.
- **Timing report.** Each request prints how long each step and each model call took.
- **Simple web page.** Upload a PDF, ask a question or click "Summarize document". The web page is served by the same Flask app.

## Architecture

## Architecture

```mermaid
flowchart TD
    A[Upload PDF] --> B[Extract text with PyMuPDF<br/>OCR scanned pages with Tesseract]
    B --> C[Split into chunks]
    C --> D{Summary request?}
    D -- yes --> S1[Pick key sentences per section<br/>with TF-IDF]
    S1 --> S2[Llama 3.2 writes the summary]
    S2 --> OUT[Answer]
    D -- no --> Q0{Asks two things?}
    Q0 -- yes --> Q1[Split into sub-questions]
    Q0 -- no --> H
    Q1 --> H[Hybrid search for each part<br/>FAISS + keyword + TF-IDF]
    H --> R[Rerank with CrossEncoder]
    R --> E[Evidence loop:<br/>Llama 3.2 answers with an exact quote]
    E --> V{Quote found in the document?<br/>Answer fits the question?}
    V -- yes --> OUT
    V -- "no, round left and a new query" --> H2[Search again with the new query<br/>and rerank]
    H2 --> E
    V -- "no, nothing left to try" --> NF[Partial answer<br/>or not present in the document]
```

The steps are connected with a LangGraph workflow: `extract -> chunk -> (summarize | qa) -> validate`.

## The agent loop

Every question that is not a summary request goes through the **evidence loop** (`docmind_rag/services/agent.py`). The loop runs at most **2 rounds**.

**In each round:**
1. The model sees the question, up to 6 passages (about 7,000 characters), and notes from earlier rounds. It replies in JSON. For each part of the question it gives an answer, the exact quote, and the passage ID. It can also suggest a search query.
2. Every answer is checked:
   - The answer must not be empty or only a variable name (`$MODEL`, `${MODEL}`).
   - The quote must be found in one of the collected passages, with at least a 90% match.
   - Numbers and names in the answer must appear in the quote or within 300 characters of it.
   - The answer must not simply repeat the question's words.
   - A short model check confirms that the quote supports the answer.
   - For name-type questions, another short check confirms that the answer fits the question.
3. The question parts are fixed before round 1. They are the user's exact question, or the sub-questions from the splitter. The model cannot reword them.

**It searches again when:**
- at least one part is still not verified, and
- there is a round left, and
- the model suggested a usable query that is not a repeat (less than 80% word overlap with earlier queries).

If the model gives no usable query, a query-rewrite step is tried once. New passages from the search are shown first in the next round.

**It tries again without searching when** an answer was rejected only because it was a variable name.

**It stops when:**
- every part is verified, or
- 2 rounds have been used, or
- there is no new, non-repeated query, or
- the new search finds no new passages, or
- the model call fails (answers that were already verified are kept).

**Result:**
- Every part verified: the answer is returned.
- Some parts verified: those answers are returned, and the missing parts are named.
- Nothing verified: "This information is not present in the document."

## Tech stack

| Area | Tools |
|---|---|
| Language model | llama3.2 (3B) via Ollama |
| Workflow | LangGraph |
| Web server and page | Flask, flask-cors, plain HTML/JavaScript |
| Search | FAISS (via LangChain), `sentence-transformers/all-MiniLM-L6-v2` embeddings, scikit-learn TF-IDF |
| Reranking | CrossEncoder `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| PDF and OCR | PyMuPDF, Tesseract (pytesseract, Pillow) |
| Other | PyTorch (CPU), Hugging Face Transformers, NumPy |

## Project structure

```
GenAI-PDF-Assistant/
├── docmind_rag/                  # the application
│   ├── app.py                    # starts Flask, builds the LangGraph workflow, registers routes
│   ├── web_ui.py                 # serves the web page (/) and handles PDF upload (/upload)
│   ├── ui/index.html             # the web page: upload, ask, summarize, show answer + quotes
│   ├── api/routes.py             # /health, /process (ask a question), /evaluate (test datasets)
│   ├── config/settings.py        # all settings; loads the embedding, reranker and RoBERTa models
│   ├── core/
│   │   ├── prompts.py            # prompts for answers, checks, splitting and summaries
│   │   └── state.py              # the data passed between workflow steps
│   ├── services/
│   │   ├── qa_pipeline.py        # workflow steps: extract, chunk, summarize, qa, validate
│   │   ├── agent.py              # question splitting and the evidence loop with all answer checks
│   │   ├── retrieval.py          # hybrid search (FAISS + exact match + TF-IDF) and query rewrite
│   │   ├── extraction.py         # PDF text extraction with OCR for scanned pages
│   │   └── chunking.py           # chunking and the summary method
│   ├── models/
│   │   ├── llm.py                # Ollama calls (plain, JSON, streaming), output limits, timing
│   │   ├── embeddings.py         # builds the FAISS index and caches it on disk
│   │   └── reranker.py           # CrossEncoder reranking and exact-match protection
│   ├── utils/
│   │   ├── metrics.py            # evaluation scores (grounding, recall@k, confidence)
│   │   ├── text.py               # text cleanup and summary-request detection
│   │   ├── helpers.py            # PDF hash, chunk cleanup, stopwords
│   │   └── timing.py             # per-step and per-model-call timing report
│   ├── events/events.py          # writes progress events to temp files
│   ├── evaluation/evaluate.py    # runs /evaluate several times and reports stability
│   ├── grounding_dataset*.json   # test questions used by /evaluate
│   └── grounding_results.json    # results saved by /evaluate
├── requirements.txt              # Python packages (pinned)
├── sample outputs/               # screenshots
├── uploads/                      # uploaded PDFs (created at runtime, not in git)
│
│   Legacy (not used by the current app):
├── frontend/                     # old web page (HTML/CSS/JS) that used the PHP files
├── ask.php                       # old PHP bridge to the Flask API (needed XAMPP)
└── upload.php                    # old PHP upload handler
```

The old root `app.py` has been removed. The app is started from `docmind_rag/app.py`.

## Setup and run (Windows)

Tested on Windows 11 with Python 3.10.

**1. Install the tools that pip does not install**
- [Python 3.10](https://www.python.org/downloads/)
- [Ollama](https://ollama.com/download). Then download the model:
  ```powershell
  ollama pull llama3.2
  ```
- Optional, only for scanned PDFs: [Tesseract OCR for Windows](https://github.com/UB-Mannheim/tesseract/wiki). The app expects it at `C:\Program Files\Tesseract-OCR\tesseract.exe`. If you install it somewhere else, change `TESSERACT_PATH` in `docmind_rag/config/settings.py`.

**2. Get the code and install the packages**
```powershell
git clone <this-repo-url>
cd GenAI-PDF-Assistant
py -3.10 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

**3. Start the app** (from the project folder, with Ollama running)
```powershell
python -m docmind_rag.app
```
The first start downloads three models from Hugging Face (several hundred MB). In our test this took about 2.5 minutes. Later starts use the downloaded copies.

**4. Open** http://127.0.0.1:5000, choose a PDF, and ask a question or click **Summarize document**.

**Using the API directly** (PowerShell):
```powershell
curl.exe -X POST http://127.0.0.1:5000/process -H "Content-Type: application/json" `
  -d '{\"pdf_path\": \"C:\\path\\to\\file.pdf\", \"question\": \"What is overfitting?\"}'
```
The reply includes `answer`, `metrics` (including the supporting quotes in `supported_parts`), and `timings`. Add `"metrics": true` to also compute the evaluation scores.

## Example questions that work

These were tested end to end on a fresh install.

| Document | Question | Answer given |
|---|---|---|
| A 21-page PDF about evaluating Flan-T5, which includes a shell script | What is the default model in the shell script? | google/flan-t5-small |
| Same PDF | Summarize this document | A bullet-point summary of the script and setup |
| Same PDF | What is the population of Paris? | This information is not present in the document. |
| A 287-page AI/ML textbook | Which detection algorithms are real-time? | YOLO and SSD |
| Same textbook | What is overfitting, and what is data drift? | (1) a quoted definition of overfitting (2) a quoted definition of data drift |
| Same textbook | Who coined the term artificial intelligence, and in which year? | (1) McCarthy (2) 1956 |

## Speed results

**Machine:** Intel Core i3-1315U, 16 GB RAM, no GPU, Windows 11. llama3.2 3B on CPU through Ollama. On this machine the model reads about 25–49 tokens per second and writes about 4–9 tokens per second, so most of the time goes to model calls.

**Measured on a fresh install (empty caches):**

| Task | Time |
|---|---|
| First app start, including downloading models | 154 s |
| 21-page PDF: first question (builds the index, loads the model in Ollama) | 60 s |
| 21-page PDF: the same question again | 15 s |
| 21-page PDF: summary | 78 s (1 model call) |
| 21-page PDF: question not in the document | 74 s |
| 287-page book: text extraction / building the search index (first time) | 3.6 s / 20 s |
| 287-page book: first question, including extraction and index | 92 s |
| 287-page book: two-part questions | 51–59 s |

**Earlier measurements on the same machine:**
- 287-page book summary: 549 s before the speed work, 165 s after it, and 0.2 s when loaded from the disk cache.
- Before the speed work, a question could run without a time limit. One model check produced more than 5,700 tokens.
- After the speed work, questions took about 12–87 s.

**What made it faster:**
- An output limit on every model call.
- One fixed context size, so Ollama does not reload the model.
- Keeping the model loaded for 30 minutes.
- Showing 6 passages instead of 8 (chosen by testing answer quality).
- At most 2 loop rounds.
- A single-pass summary when the key sentences fit.
- Disk caches for the index and summaries.
- Computing evaluation scores only when asked.

## Limitations
- The small local model can miss answers or give inconsistent ones, especially for code.
- Answers are slow on a CPU; two-part questions can take 2-3 minutes.
- Summaries are not quote-checked.
- Only basic English text is kept; other languages and symbols are removed.
- It is a local prototype with no login, not ready for public use.
## Future improvements
- Try a larger model for better accuracy.
- Keep non-English text during extraction.
- Add a labelled test set to measure accuracy.
