import os
import hashlib

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain.schema import Document
from docmind_rag.config.settings import (
    embedding_model, FAISS_CACHE_SIZE, CACHE_DIR, EMBED_MODEL, RAG_CHUNK_SIZE, CHUNK_OVERLAP,
)
from docmind_rag.utils import metrics

_faiss_cache: dict = {}


def _disk_dir(chunks: list, pdf_hash: str) -> str:
    """One folder per PDF + chunking setup + embedding model, so a change to
    any of them builds a new index instead of loading a stale one."""
    tag = hashlib.md5(f"{EMBED_MODEL}|{RAG_CHUNK_SIZE}|{CHUNK_OVERLAP}|{len(chunks)}".encode()).hexdigest()[:8]
    return os.path.join(CACHE_DIR, "faiss", f"{pdf_hash}_{tag}")


def _load(path: str, chunks: list):
    try:
        index = FAISS.load_local(path, embedding_model, allow_dangerous_deserialization=True)
        if index.index.ntotal != len(chunks):
            return None
        vec_file = os.path.join(path, "prefix_vecs.npy")
        if os.path.exists(vec_file):
            metrics.load_prefix_embeddings(chunks, np.load(vec_file))
        return index
    except Exception as e:
        print(f"[FAISS] ⚠️ Disk cache unreadable ({e}) → rebuilding")
        return None


def build_faiss_index(chunks: list, pdf_hash: str):
    if pdf_hash in _faiss_cache:
        print(f"[FAISS] ✅ Cache hit for {pdf_hash[:8]}...")
        return _faiss_cache[pdf_hash]
    path = _disk_dir(chunks, pdf_hash)
    index = _load(path, chunks) if os.path.isdir(path) else None
    if index is not None:
        print(f"[FAISS] ✅ Loaded from disk: {path}")
    else:
        print(f"[FAISS] Building fresh index ({len(chunks)} chunks)...")
        docs  = [Document(page_content=c, metadata={"chunk_id": i})
                 for i, c in enumerate(chunks)]
        index = FAISS.from_documents(docs, embedding_model)
        try:
            os.makedirs(path, exist_ok=True)
            index.save_local(path)
            # chunk-prefix embeddings used by recall@k / the safety net
            np.save(os.path.join(path, "prefix_vecs.npy"), metrics.prefix_embeddings(chunks))
            print(f"[FAISS] Saved to disk: {path}")
        except Exception as e:
            print(f"[FAISS] ⚠️ Could not save to disk: {e}")
    _faiss_cache[pdf_hash] = index
    if len(_faiss_cache) > FAISS_CACHE_SIZE:
        oldest = next(iter(_faiss_cache))
        del _faiss_cache[oldest]
    print(f"[FAISS] Index ready | cache size={len(_faiss_cache)}")
    return index
