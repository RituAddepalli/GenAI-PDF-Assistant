"""Per-request latency log: phase timings and every LLM call.

The Flask server runs with threaded=False, so one recorder at a time is enough.
routes.py calls start() at the start of a request and report() at the end.
"""
import time
from contextlib import contextmanager

_rec = {"phases": [], "llm": [], "t0": 0.0}


def start():
    _rec["phases"], _rec["llm"], _rec["t0"] = [], [], time.time()


@contextmanager
def phase(name: str):
    t = time.time()
    try:
        yield
    finally:
        _rec["phases"].append((name, time.time() - t))


def add_phase(name: str, secs: float):
    _rec["phases"].append((name, secs))


def record_llm(name: str, secs: float, prompt_tokens, output_tokens, load_secs=0.0):
    _rec["llm"].append((name, secs, prompt_tokens or 0, output_tokens or 0, load_secs or 0.0))


def report() -> dict:
    total = time.time() - _rec["t0"]
    phases, llm = list(_rec["phases"]), list(_rec["llm"])
    llm_secs = sum(c[1] for c in llm)
    lines = ["", "[TIMING] ───────────────────────────────────────────────",
             f"[TIMING] {'phase':<34}{'secs':>8}"]
    for name, secs in phases:
        lines.append(f"[TIMING] {name:<34}{secs:>8.2f}")
    for i, (name, secs, pt, ot, load) in enumerate(llm, 1):
        extra = f" (load {load:.1f}s)" if load > 0.5 else ""
        lines.append(f"[TIMING]   LLM {i}: {name:<26}{secs:>8.2f}   prompt={pt} out={ot}{extra}")
    lines.append(f"[TIMING] {'LLM total (' + str(len(llm)) + ' calls)':<34}{llm_secs:>8.2f}")
    lines.append(f"[TIMING] {'TOTAL':<34}{total:>8.2f}")
    print("\n".join(lines), flush=True)
    return {"total_sec": round(total, 2),
            "phases": [{"name": n, "sec": round(s, 2)} for n, s in phases],
            "llm_calls": [{"name": n, "sec": round(s, 2), "prompt_tokens": pt,
                           "output_tokens": ot, "load_sec": round(ld, 2)}
                          for n, s, pt, ot, ld in llm]}
