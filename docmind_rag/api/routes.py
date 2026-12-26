#single pdf 
import os
import json
import time

from flask import request, jsonify

from docmind_rag.models.llm import call_llama, _ttft_tracker, ollama_status
from docmind_rag.core.state import DocState
from docmind_rag.services.extraction import _extraction_cache
from docmind_rag.services.chunking import _summary_cache
from docmind_rag.models.embeddings import _faiss_cache
from docmind_rag.events.events import emit_event, cleanup_queue
from docmind_rag.utils import timing
from docmind_rag.config.settings import OLLAMA_MODEL, device, MAX_QUESTION_CHARS

def register_routes(app, workflow):
    """Register all Flask routes onto the given app instance."""

    # ============================================================
    # FLASK ROUTES
    # ============================================================
    @app.route("/health", methods=["GET"])
    def health():
        return jsonify({
            "status": "ok",
            "model":  OLLAMA_MODEL,
            "device": "cuda" if device == 0 else "cpu",
            "faiss_cached":     len(_faiss_cache),
            "extracted_pdfs":   len(_extraction_cache),
            "summaries_cached": len(_summary_cache),
            "ollama":           ollama_status(),
        })

    @app.route("/process", methods=["POST"])
    def process():
        data = request.json
        if not data:
            return jsonify({"error": "Request body must be JSON"}), 400

        pdf_path   = data.get("pdf_path", "").strip()
        question   = data.get("question", "").strip()
        request_id = data.get("request_id", "")

        if not pdf_path:
            return jsonify({"error": "Missing required field: pdf_path"}), 400
        if not question:
            return jsonify({"error": "Missing required field: question"}), 400
        if len(question) > MAX_QUESTION_CHARS:
            return jsonify({"error": f"Question too long (max {MAX_QUESTION_CHARS} chars)"}), 400
        if not os.path.exists(pdf_path):
            return jsonify({"error": f"PDF not found: {pdf_path}"}), 404
        if not pdf_path.lower().endswith(".pdf"):
            return jsonify({"error": "Only PDF files are supported"}), 400

        emit_event(request_id, "extract_start", "📄 Extracting PDF text...")

        initial_state: DocState = {
            "pdf_path":       pdf_path,
            "question":       question,
            "extracted_text": "",
            "chunks":         [],
            "summary_chunks": [],
            "faiss_index":    None,
            "answer":         "",
            "metrics":        {},
            "doc_type":       "general",
            "query_type":     "",
            "retry_count":    0,
            "start_time":     time.time(),
            "page_count":     0,
            "char_count":     0,
            "request_id":     request_id,
            "want_metrics":   bool(data.get("metrics", False)),
        }

        try:
            request_start = time.time()
            timing.start()
            emit_event(request_id, "workflow_start", "⚙️ LangGraph workflow started...")
            result      = workflow.invoke(initial_state)
            m           = result["metrics"]
            total_e2e   = round(time.time() - request_start, 2)
            m["e2e_latency_sec"] = total_e2e

            real_ttft = _ttft_tracker.pop(request_id, None)
            if real_ttft is not None:
                m["ttft_sec"] = real_ttft
            else:
                m["ttft_sec"] = m.get("ttft_sec", total_e2e)

            timings = timing.report()
            timings["ollama"] = ollama_status()
            print(f"[OLLAMA] {timings['ollama']}")
            print(f"[LATENCY] E2E={total_e2e}s | TTFT={m['ttft_sec']}s | TPS={m.get('tps',0)}")
            if m.get("type") == "qa":
                print(f"[QUALITY] Grounding={m.get('answer_grounding',0)}% | "
                      f"Retrieval={m.get('retrieval_score',0)}% | "
                      f"Precision={m.get('context_precision',0)}% | "
                      f"Recall={m.get('recall_at_k',0)}% | "
                      f"Confidence={m.get('confidence_score',0)}%")

            emit_event(request_id, "done", "✅ Processing complete!")
            cleanup_queue(request_id)

            v1 = {
                "type":                 m.get("type", ""),
                "response_time_sec":    round(m.get("response_time_sec", 0), 2),
                "extraction_time_sec":  round(m.get("extraction_time_sec", 0), 2),
                "pages_processed":      m.get("pages_processed", 0),
                "characters_processed": m.get("characters_processed", 0),
                "words_processed":      m.get("words_processed", 0),
            }
            if m.get("type") == "summary":
                v1["summary_time_sec"]     = round(m.get("summary_time_sec", 0), 2)
                v1["summary_length_words"] = m.get("summary_length_words", 0)
            if m.get("type") == "qa":
                v1["qa_time_sec"]      = round(m.get("qa_time_sec", 0), 2)
                v1["confidence_score"] = round(m.get("confidence_score", 0), 2)

            v2 = {
                "ttft_sec":          round(m.get("ttft_sec", 0), 2),
                "e2e_latency_sec":   round(m.get("e2e_latency_sec", 0), 2),
                "tps":               m.get("tps", 0),
                "doc_type":          m.get("doc_type", "general"),
                "query_type":        m.get("query_type", ""),
                "model_used":        m.get("model_used", ""),
                "chunks_created":    m.get("chunks_created", 0),
                "retry_count":       m.get("retry_count", 0),
                "llm_calls":         m.get("llm_calls", 0),
                "retrieval_score":   m.get("retrieval_score", 0),
                "context_precision": m.get("context_precision", 0),
                "answer_grounding":  m.get("answer_grounding", 0),
                "recall_at_k":       m.get("recall_at_k", 0),
                # trace: which route ran and why the answer was accepted/rejected
                "route":             m.get("route", ""),
                "accept_reason":     m.get("accept_reason", ""),
            }
            for key in ("agent_steps", "search_queries", "evidence_chunks",
                        "supported_parts", "missing_parts", "question_parts"):
                if key in m:
                    v2[key] = m[key]
            if m.get("type") == "summary":
                v2["parallel_workers"] = m.get("parallel_workers", 0)
                v2["map_time_sec"]     = round(m.get("map_time_sec", 0), 2)
                v2["reduce_time_sec"]  = round(m.get("reduce_time_sec", 0), 2)
            if m.get("type") == "qa":
                v2["chunks_retrieved"] = m.get("chunks_retrieved", 0)
                v2["decision_type"]    = m.get("decision_type", "accepted")
                v2["confidence_raw"]   = m.get("confidence_raw", 0.0)

            return jsonify({
                "answer":     result["answer"],
                "metrics":    {**v1, **v2},
                "metrics_v1": v1,
                "metrics_v2": v2,
                "timings":    timings,
            })

        except Exception as e:
            return jsonify({
                "answer":     f"Error: {str(e)}",
                "metrics":    {},
                "metrics_v1": {},
                "metrics_v2": {}
            })

    def is_refusal_answer(answer: str) -> bool:
        if not answer or len(answer.strip()) < 3:
            return True
        prompt = (
            f"Does this answer say that the requested information "
            f"was not found, not present, or not available?\n\n"
            f"Answer: {answer}\n\n"
            f"Reply with YES or NO only."
        )
        try:
            result = call_llama(prompt, temperature=0.0, label="refusal check", max_tokens=5).strip().upper()
            is_refusal = "YES" in result
            print(f"[Refusal] '{answer[:60]}' → {'REFUSAL' if is_refusal else 'FACTUAL'}")
            return is_refusal
        except Exception:
            return False

    @app.route("/evaluate", methods=["POST"])
    def evaluate():
        try:
            data        = request.json or {}
            pdf_path    = data.get("pdf_path", "").strip()
            run_desc    = data.get("run_description", f"run_{int(time.time())}")

            if not pdf_path or not os.path.exists(pdf_path):
                return jsonify({"error": f"PDF not found: {pdf_path}"}), 404

            # Optional "dataset": "crop" | "ethics" | "news" → grounding_dataset_<name>.json.
            # Omitted → grounding_dataset.json (the default, unchanged behaviour).
            dataset_name = (data.get("dataset") or "").strip().lower()
            if dataset_name and not dataset_name.isalnum():
                return jsonify({"error": f"Invalid dataset name: {dataset_name}"}), 400
            dataset_file = (f"grounding_dataset_{dataset_name}.json" if dataset_name
                            else "grounding_dataset.json")
            dataset_path = os.path.join(os.path.dirname(__file__), "..", dataset_file)
            if not os.path.exists(dataset_path):
                return jsonify({"error": f"{dataset_file} not found in docmind_rag/"}), 404

            with open(dataset_path, "r") as f:
                dataset = json.load(f)

            questions = dataset.get("questions", [])
            if not questions:
                return jsonify({"error": f"No questions found in {dataset_file}"}), 400

            results       = []
            pass_count    = 0
            partial_count = 0
            fail_count    = 0

            print(f"[Evaluate] Starting evaluation run: {run_desc}")
            print(f"[Evaluate] PDF: {pdf_path}")
            print(f"[Evaluate] Questions: {len(questions)}")

            for q in questions:
                try:
                    q_id       = q["id"]
                    question   = q["question"]
                    query_type = q.get("query_type", "FACTUAL_QA")
                    keywords   = [kw.lower() for kw in q.get("expected_keywords", [])]
                    threshold  = q.get("pass_threshold", 1)
                    max_score  = q.get("max_score", len(keywords))
                    is_halluc  = q.get("hallucination_test", False)
                    is_roberta = q.get("roberta_test", False)

                    if q.get("skip", False):
                        print(f"[Evaluate] Q{q_id}: ⏭️ SKIPPED")
                        continue

                    print(f"[Evaluate] Q{q_id}: {question[:60]}...")

                    initial_state: DocState = {
                        "pdf_path":       pdf_path,
                        "question":       question,
                        "extracted_text": "",
                        "chunks":         [],
                        "summary_chunks": [],
                        "faiss_index":    None,
                        "answer":         "",
                        "metrics":        {},
                        "doc_type":       "general",
                        "query_type":     "",
                        "retry_count":    0,
                        "start_time":     time.time(),
                        "page_count":     0,
                        "char_count":     0,
                        "request_id":     "",
                        "want_metrics":   True,   # grading below uses grounding
                    }

                    try:
                        result     = workflow.invoke(initial_state)
                        answer     = result.get("answer", "")
                        metrics    = result.get("metrics", {})
                        model_used = metrics.get("model_used", "unknown")
                        recall_k   = metrics.get("recall_at_k", 0)
                        grounding  = metrics.get("answer_grounding", 0)
                        confidence = metrics.get("confidence_score", 0)
                        print(f"[Evaluate] Q{q_id} actual answer: {answer[:300]}")
                    except Exception as invoke_err:
                        print(f"[Evaluate] Q{q_id} workflow error: {invoke_err}")
                        answer     = f"ERROR: {str(invoke_err)}"
                        metrics    = {}
                        model_used = "error"
                        recall_k   = 0
                        grounding  = 0
                        confidence = 0

                    answer_lower = answer.lower()
                    keyword_hits = 0

                    # ✅ Detect short answers (IMPORTANT FIX)
                    short_answer = len(answer.split()) <= 3

                    hallucination_detected = False

                    # ✅ Apply grounding ONLY for long answers
                    if not is_halluc and grounding < 60 and not short_answer:
                        hallucination_detected = True
                        print(f"[Eval] ❌ Low grounding ({grounding:.1f}%) → hallucination detected")

                    if is_halluc:
                        found_safe = is_refusal_answer(answer)

                        if found_safe:
                            verdict = "PASS"
                            keyword_hits = max_score
                            hallucination_detected = False
                        else:
                            verdict = "FAIL"
                            keyword_hits = 0
                            hallucination_detected = True
                            print(f"[Halluc] ❌ Answer is not a refusal — hallucination detected")

                    else:
                        # 🔥 FIRST → hallucination override
                        if hallucination_detected:
                            verdict = "FAIL"
                            keyword_hits = 0
                            print(f"[Eval] ❌ Forced FAIL due to low grounding")

                        else:
                            # 🔥 THEN → keyword evaluation
                            keyword_hits = sum(1 for kw in keywords if kw in answer_lower)

                            if keyword_hits >= threshold:
                                verdict = "PASS"
                            elif keyword_hits >= max(1, threshold // 2):
                                verdict = "PARTIAL"
                            else:
                                verdict = "FAIL"
                    if verdict == "PASS":
                        pass_count += 1
                    elif verdict == "PARTIAL":
                        partial_count += 1
                    else:
                        fail_count += 1

                    result_entry = {
                        "id":               q_id,
                        "question":         question,
                        "query_type":       query_type,
                        "verdict":          verdict,
                        "keyword_hits":     keyword_hits,
                        "max_score":        max_score,
                        "pass_threshold":   threshold,
                        "model_used":       model_used,
                        "recall_at_k":      round(recall_k, 1),
                        "answer_grounding": round(grounding, 1),
                        "confidence":       round(confidence, 1),
                        "hallucination":    hallucination_detected,
                        "roberta_test":     is_roberta,
                        "actual_answer":    answer[:300],
                        "tests":            q.get("tests", "")
                    }
                    results.append(result_entry)

                    verdict_icon = "✅" if verdict == "PASS" else "⚠️" if verdict == "PARTIAL" else "❌"
                    print(f"[Evaluate] Q{q_id} {verdict_icon} {verdict} | "
                          f"hits={keyword_hits}/{max_score} | model={model_used} | "
                          f"recall={recall_k:.1f}% | confidence={confidence:.1f}%")

                except Exception as q_err:
                    print(f"[Evaluate] Q{q.get('id','?')} unexpected error: {q_err}")
                    continue

            total = len(results)
            if total == 0:
                return jsonify({"error": "All questions were skipped or failed"}), 400

            pass_rate = round(pass_count / total * 100, 1)
            run_summary = {
                "run_id":          run_desc,
                "date":            time.strftime("%Y-%m-%d %H:%M:%S"),
                "pdf":             os.path.basename(pdf_path),
                "dataset":         dataset_file,
                "total_questions": total,
                "pass":            pass_count,
                "partial":         partial_count,
                "fail":            fail_count,
                "pass_rate":       pass_rate,
                "results":         results
            }

            results_path = os.path.join(os.path.dirname(__file__), "..", "grounding_results.json")
            try:
                if os.path.exists(results_path):
                    with open(results_path, "r") as f:
                        existing = json.load(f)
                else:
                    existing = {"runs": []}
                existing["runs"].append(run_summary)
                with open(results_path, "w") as f:
                    json.dump(existing, f, indent=2)
                print(f"[Evaluate] Results saved to grounding_results.json")
            except Exception as save_err:
                print(f"[Evaluate] Warning: could not save results: {save_err}")

            print(f"[Evaluate] ✅ Done | Pass={pass_count} Partial={partial_count} "
                  f"Fail={fail_count} | Pass rate={pass_rate}%")

            return jsonify({
                "run_id":          run_desc,
                "total_questions": total,
                "pass":            pass_count,
                "partial":         partial_count,
                "fail":            fail_count,
                "pass_rate":       f"{pass_rate}%",
                "results":         results
            })

        except Exception as fatal_err:
            print(f"[Evaluate] ❌ Fatal error: {fatal_err}")
            import traceback
            traceback.print_exc()
            return jsonify({"error": f"Fatal evaluation error: {str(fatal_err)}"}), 500
