import json
import time
import ollama
from docmind_rag.config.settings import OLLAMA_MODEL, LLM_NUM_CTX, OLLAMA_KEEP_ALIVE
from docmind_rag.events.events import emit_event
from docmind_rag.utils import timing

_ttft_tracker = {}

LLM_ERROR_PREFIX = "LLaMA error:"


def is_llm_error(text) -> bool:
    """True when a call_llama / call_llama_streaming result is an error, not an answer
    (e.g. Ollama not running). Callers must not score or return it as an answer."""
    return isinstance(text, str) and text.startswith(LLM_ERROR_PREFIX)

def _record(label, t0, response):
    """Log one call's time and token counts (Ollama reports them on the reply)."""
    get = (lambda k: response.get(k)) if isinstance(response, dict) else (lambda k: getattr(response, k, None))
    timing.record_llm(label, time.time() - t0, get("prompt_eval_count"), get("eval_count"),
                      (get("load_duration") or 0) / 1e9)


def _options(temperature, max_tokens):
    # always the same num_ctx: a different value makes Ollama reload the model
    opts = {"num_ctx": LLM_NUM_CTX, "temperature": temperature}
    if max_tokens:
        opts["num_predict"] = max_tokens
    return opts


def first_json_object(raw: str):
    """The first complete JSON object in `raw` (ignores anything after it), else None."""
    start = raw.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(raw[start:])
        return obj if isinstance(obj, dict) else None
    except ValueError:
        return None


def call_llama(prompt: str, temperature: float = 0.0,
               label: str = "llm", max_tokens: int = None) -> str:
    t0 = time.time()
    try:
        response = ollama.chat(model=OLLAMA_MODEL,
            options=_options(temperature, max_tokens), keep_alive=OLLAMA_KEEP_ALIVE,
            messages=[{"role": "user", "content": prompt}])
        _record(label, t0, response)
        return response['message']['content'].strip()
    except Exception as e:
        return f"LLaMA error: {str(e)}"


def call_llama_json(prompt: str, temperature: float = 0.0,
                    label: str = "llm_json", max_tokens: int = None):
    """Ask for one JSON object (Ollama format="json" keeps the output valid JSON).
    Returns (dict, raw_text). On an Ollama failure dict is None and raw_text is
    an LLM error string; on unparsable output dict is {}."""
    t0 = time.time()
    try:
        response = ollama.chat(model=OLLAMA_MODEL, format="json",
            options=_options(temperature, max_tokens), keep_alive=OLLAMA_KEEP_ALIVE,
            messages=[{"role": "user", "content": prompt}])
        _record(label, t0, response)
        raw = response['message']['content'].strip()
    except Exception as e:
        return None, f"LLaMA error: {str(e)}"
    obj = first_json_object(raw)
    return (obj if obj is not None else {}), raw


def call_llama_streaming(prompt: str, request_id: str,
                         temperature: float = 0.0, label: str = "llm_stream",
                         max_tokens: int = None) -> str:
    global _ttft_tracker
    full_response = ""
    first_token   = True
    stream_start  = time.time()
    try:
        stream = ollama.chat(model=OLLAMA_MODEL,
            options=_options(temperature, max_tokens), keep_alive=OLLAMA_KEEP_ALIVE,
            messages=[{"role": "user", "content": prompt}],
            stream=True)
        last = None
        for chunk in stream:
            last = chunk
            token = chunk["message"]["content"]
            if token:
                if first_token and request_id:
                    ttft = round(time.time() - stream_start, 2)
                    _ttft_tracker[request_id] = ttft
                    print(f"[STREAM] First token in {ttft}s")
                    first_token = False
                full_response += token
                emit_event(request_id, "token", token)
        if last is not None:
            _record(label, stream_start, last)
        return full_response.strip(), round(time.time() - stream_start, 2)
    except Exception as e:
        return f"LLaMA error: {str(e)}", 0.0


def ollama_status() -> list:
    """What `ollama ps` shows: loaded models, context size and CPU/GPU split."""
    try:
        out = []
        for m in ollama.ps().models:
            size, vram = m.size or 0, m.size_vram or 0
            gpu = round(100 * vram / size) if size else 0
            out.append({"model": m.model, "size_gb": round(size / 1e9, 2),
                        "processor": f"{100 - gpu}% CPU / {gpu}% GPU",
                        "context": getattr(m, "context_length", None),
                        "expires_at": str(m.expires_at)})
        return out
    except Exception as e:
        return [{"error": str(e)}]
