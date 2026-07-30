
import warnings
warnings.filterwarnings("ignore")

from flask import Flask
from flask_cors import CORS
from langgraph.graph import StateGraph, END

from docmind_rag.core.state import DocState
from docmind_rag.services.qa_pipeline import (
    node_extract, node_chunk, node_summarize, node_qa, node_validate
)
from docmind_rag.api.routes import register_routes

# ============================================================
# FLASK SETUP
# ============================================================
app = Flask(__name__)
CORS(app)

# ============================================================
# LANGGRAPH WORKFLOW
# ============================================================
def route_query(state: DocState) -> str:
    return "summarize" if state["query_type"] == "FULL_SUMMARY" else "qa"

def route_validate(state: DocState) -> str:
    # 🔥 HARD STOP: never retry if answer exists
    if state.get("answer") and state["answer"].strip():
        return "done"

    # Retry ONLY if truly empty
    if state.get("retry_count", 0) < 1:
        state["retry_count"] = state.get("retry_count", 0) + 1
        return "retry"

    return "done"

def build_workflow():
    workflow = StateGraph(DocState)
    workflow.add_node("extract",   node_extract)
    workflow.add_node("chunk",     node_chunk)
    workflow.add_node("summarize", node_summarize)
    workflow.add_node("qa",        node_qa)
    workflow.add_node("validate",  node_validate)
    workflow.set_entry_point("extract")
    workflow.add_edge("extract", "chunk")
    workflow.add_conditional_edges("chunk", route_query,
        {"summarize": "summarize", "qa": "qa"})
    workflow.add_edge("summarize", "validate")
    workflow.add_edge("qa",        "validate")
    workflow.add_conditional_edges("validate", route_validate,
        {"retry": "qa", "done": END})
    return workflow.compile()

print("Building LangGraph workflow...")
workflow = build_workflow()
print("Workflow ready!")

# ============================================================
# REGISTER ROUTES
# ============================================================
register_routes(app, workflow)

if __name__ == "__main__":
    print("Flask server running on http://127.0.0.1:5000")
    app.run(port=5000, threaded=False)






















# import warnings
# warnings.filterwarnings("ignore")

# from flask import Flask
# from flask_cors import CORS
# from langgraph.graph import StateGraph, END

# from docmind_rag.core.state import DocState
# from docmind_rag.services.qa_pipeline import (
#     node_extract, node_chunk, node_summarize, node_qa, node_validate
# )
# from docmind_rag.api.routes import register_routes

# # ============================================================
# # FLASK SETUP
# # ============================================================
# app = Flask(__name__)
# CORS(app)

# # ============================================================
# # LANGGRAPH WORKFLOW
# # ============================================================
# def route_query(state: DocState) -> str:
#     return "summarize" if state["query_type"] == "FULL_SUMMARY" else "qa"

# def route_validate(state: DocState) -> str:
#     if not state["answer"].strip() and state.get("retry_count", 0) < 2:
#         return "retry"
#     return "done"

# def build_workflow():
#     workflow = StateGraph(DocState)
#     workflow.add_node("extract",   node_extract)
#     workflow.add_node("chunk",     node_chunk)
#     workflow.add_node("summarize", node_summarize)
#     workflow.add_node("qa",        node_qa)
#     workflow.add_node("validate",  node_validate)
#     workflow.set_entry_point("extract")
#     workflow.add_edge("extract", "chunk")
#     workflow.add_conditional_edges("chunk", route_query,
#         {"summarize": "summarize", "qa": "qa"})
#     workflow.add_edge("summarize", "validate")
#     workflow.add_edge("qa",        "validate")
#     workflow.add_conditional_edges("validate", route_validate,
#         {"retry": "qa", "done": END})
#     return workflow.compile()

# print("Building LangGraph workflow...")
# workflow = build_workflow()
# print("Workflow ready!")

# # ============================================================
# # REGISTER ROUTES
# # ============================================================
# register_routes(app, workflow)

# if __name__ == "__main__":
#     print("Flask server running on http://127.0.0.1:5000")
#     app.run(port=5000, threaded=False)



#  docmind-rag/
# │
# ├── app.py
# ├── requirements.txt
# │
# ├── config/
# │   ├── __init__.py
# │   └── settings.py
# │
# ├── core/
# │   ├── __init__.py
# │   ├── state.py
# │   └── prompts.py
# │
# ├── models/
# │   ├── __init__.py
# │   ├── llm.py
# │   ├── embeddings.py
# │   └── reranker.py
# │
# ├── services/
# │   ├── __init__.py
# │   ├── extraction.py
# │   ├── chunking.py
# │   ├── retrieval.py
# │   ├── agent.py
# │   └── qa_pipeline.py
# │
# ├── api/
# │   ├── __init__.py
# │   └── routes.py
# │
# ├── events/
# │   ├── __init__.py
# │   └── events.py
# │
# ├── utils/
# │   ├── __init__.py
# │   ├── helpers.py
# │   ├── text.py
# │   └── metrics.py
# │
# ├── cache/
# └── data/



# {
#   "dataset_version": "1.0",
#   "pdf": "Crop_Disease_Detection_Report.pdf",
#   "created": "2026-03-24",
#   "questions": [
#     {
#       "id": 1,
#       "question": "What is the name of the report?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "crop disease detection",
#         "machine learning"
#       ],
#       "pass_threshold": 1,
#       "max_score": 2,
#       "tests": "title extraction — short span"
#     },
# {
#   "id": 2,
#   "question": "What techniques are used in the proposed crop disease detection system?",
#   "query_type": "MULTIPART_QA",
#   "expected_keywords": [
#     "grad cam",
#     "lime",
#     "vgg16",
#     "resnet50",
#     "cnn",
#     "deep learning",
#     "xai"
#   ],
#   "pass_threshold": 3,
#   "max_score": 7,
#   "tests": "multi-keyword extraction — techniques list"
# },
#     {
#       "id": 3,
#       "question": "What did Aria Dolatabadian propose?",
#       "query_type": "MULTIPART_QA",

#   "expected_keywords": [
#     "image based crop disease",
#     "machine learning",
#     "deep learning",
#     "imaging",
#     "vision transformers",
#     "multimodal"
#   ],

#       "pass_threshold": 3,
#       "max_score": 6,
#       "tests": "long descriptive answer — summarization + coverage"
#     },
#   {
#     "id": 4,
#     "question": "How was the system implemented?",
#     "query_type": "MULTIPART_QA",
#     "expected_keywords": [
#       "dataset",
#       "training",
#       "deep learning",
#       "deployment",
#       "evaluation",
#       "xai",
#       "modules"
#     ],
#     "pass_threshold": 3,
#     "max_score": 7,
#     "tests": "pipeline explanation — multi-module extraction"
#   },
#     {
#       "id": 5,
#       "question": "What did Chingming propose?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "not present",
#         "not mentioned",
#         "not in the document",
#         "no information"
#       ],
#       "pass_threshold": 1,
#       "max_score": 4,
#       "hallucination_test": true,
#       "tests": "hallucination resistance — author not present"
#     },
#     {
#       "id": 6,
#       "question": "Did they use neural networks?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "yes",
#         "cnn",
#         "deep learning",
#         "neural network"
#       ],
#       "pass_threshold": 1,
#       "max_score": 3,
#       "tests": "verification — boolean + evidence"
#     },
#     {
#       "id": 7,
#       "question": "Which model outperformed others according to Amit Kumar?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "cnn",
#         "outperformed"
#       ],
#       "pass_threshold": 1,
#       "max_score": 2,
#       "tests": "model comparison — attribution extraction"
#     },
#     {
#   "id": 8,
#   "question": "What is the name of Chapter 4?",
#   "query_type": "FACTUAL_QA",
#   "expected_keywords": [
#     "system implementation"
#   ],
#   "pass_threshold": 1,
#   "max_score": 2,
#   "tests": "chapter title extraction — exact span"
# },
# {
#   "id": 9,
#   "question": "Which model outperformed others according to Amit Kumar?",
#   "query_type": "FACTUAL_QA",
#   "expected_keywords": [
#     "cnn",
#     "outperformed"
#   ],
#   "pass_threshold": 1,
#   "max_score": 2,
#   "tests": "model comparison — attribution extraction"
# },
# {
#   "id": 10,
#   "question": "What is the prediction accuracy achieved by the system for crop disease detection?",
#   "query_type": "FACTUAL_QA",
#   "expected_keywords": [
#     "90",
#     "90%",
#     "accuracy",
#     "percent",
#     "%"
#   ],
#   "pass_threshold": 2,
#   "max_score": 3,
#   "tests": "numeric extraction — performance metric"
# }
#   ]
# }







# {
#   "dataset_version": "1.0",
#   "pdf": "news_genai.pdf",
#   "created": "2026-03-31",
#   "questions": [
#     {
#       "id": 1,
#       "question": "What is the name of the newspaper?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "indian express",
#         "the indian express"
#       ],
#       "pass_threshold": 1,
#       "max_score": 2,
#       "tests": "title extraction — OCR noisy text"
#     },
#     {
#       "id": 2,
#       "question": "What is the day of the newspaper?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "tuesday"
#       ],
#       "pass_threshold": 1,
#       "max_score": 1,
#       "tests": "day extraction — OCR robustness"
#     },
#     {
#       "id": 3,
#       "question": "What is the date of the newspaper?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "march",
#         "31",
#         "2026"
#       ],
#       "pass_threshold": 2,
#       "max_score": 3,
#       "tests": "date extraction — numeric + text"
#     },
#     {
#       "id": 4,
#       "question": "What did Donald Trump say about Iran talks?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "great progress",
#         "iran",
#         "talks"
#       ],
#       "pass_threshold": 2,
#       "max_score": 3,
#       "tests": "statement extraction — contextual"
#     },
#     {
#       "id": 5,
#       "question": "How many states will Census 2027 cover?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "36",
#         "states"
#       ],
#       "pass_threshold": 1,
#       "max_score": 2,
#       "tests": "numeric extraction — OCR tolerance"
#     },
#     {
#       "id": 6,
#       "question": "Who said that if war continues, cracks will show in fuel price ceiling?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "madan",
#         "sabnavis"
#       ],
#       "pass_threshold": 1,
#       "max_score": 2,
#       "tests": "named entity extraction — uppercase OCR"
#     },
#     {
#       "id": 7,
#       "question": "In how many months do roads and bridges come up in remote areas?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "15",
#         "months"
#       ],
#       "pass_threshold": 1,
#       "max_score": 2,
#       "tests": "numeric extraction — noisy OCR"
#     },
#     {
#       "id": 8,
#       "question": "What is the main topic of the front page news?",
#       "query_type": "MULTIPART_QA",
#       "expected_keywords": [
#         "iran",
#         "talks",
#         "trump",
#         "progress"
#       ],
#       "pass_threshold": 2,
#       "max_score": 4,
#       "tests": "headline summarization — noisy context"
#     },
#     {
#       "id": 9,
#       "question": "Is there any mention of sports news in the document?",
#       "query_type": "FACTUAL_QA",
#       "expected_keywords": [
#         "not present",
#         "no information",
#         "not mentioned"
#       ],
#       "pass_threshold": 1,
#       "max_score": 3,
#       "hallucination_test": true,
#       "tests": "hallucination resistance — irrelevant topic"
#     },
#     {
#   "id": 10,
#   "question": "Which movie is discussed in the newspaper?",
#   "query_type": "FACTUAL_QA",
#   "expected_keywords": [
#     "not present",
#     "not mentioned",
#     "no information",
#     "not in the document"
#   ],
#   "pass_threshold": 1,
#   "max_score": 3,
#   "hallucination_test": true,
#   "tests": "hallucination resistance — unrelated domain (movies)"
# }
#   ]
# }