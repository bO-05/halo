"""Minimal Nebius Token Factory client with spend tracking (key from env NEBIUS_API_KEY, never logged)."""
import json, os, time, threading, urllib.request, urllib.error
BASE = "https://api.tokenfactory.nebius.com/v1"
PRICES = {  # $/1M tokens (input, output) from tokenfactory public models_info, 2026-12-02
    "openai/gpt-oss-120b": (0.15, 0.60),
    "Qwen/Qwen3-30B-A3B-Instruct-2507": (0.10, 0.30),
    "deepseek-ai/DeepSeek-V4.1-Flash-1017": (0.30, 1.20),
}
LEDGER = os.path.join(os.path.dirname(__file__), "..", "data", "spend_ledger.jsonl")
HARD_STOP = 38.0  # v4 round: Nebius total must stay < $40
_lock = threading.Lock()

class BudgetExceeded(Exception): pass

def spent():
    if not os.path.exists(LEDGER): return 0.0
    return sum(json.loads(l)["usd"] for l in open(LEDGER))

_cache = {"usd": None}
def _add(model, usage, tag):
    pi, po = PRICES[model]
    usd = usage.get("prompt_tokens", 0) / 1e6 * pi + usage.get("completion_tokens", 0) / 1e6 * po
    with _lock:
        if _cache["usd"] is None: _cache["usd"] = spent()
        _cache["usd"] += usd
        os.makedirs(os.path.dirname(LEDGER), exist_ok=True)
        with open(LEDGER, "a") as f:
            f.write(json.dumps({"t": time.time(), "model": model, "tag": tag, "in": usage.get("prompt_tokens", 0),
                                "out": usage.get("completion_tokens", 0), "usd": usd}) + "\n")
    return usd

def total():
    # re-read the shared ledger every 20 s so several generator processes respect one global hard stop
    with _lock:
        now = time.time()
        if _cache["usd"] is None or now - _cache.get("t", 0) > 20:
            _cache["usd"] = spent(); _cache["t"] = now
        return _cache["usd"]

def chat(model, messages, tag="", retries=4, **kw):
    if total() >= HARD_STOP: raise BudgetExceeded(f"spent {total():.2f} >= {HARD_STOP}")
    body = {"model": model, "messages": messages, **kw}
    for a in range(retries):
        try:
            req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(body).encode(),
                headers={"content-type": "application/json", "authorization": "Bearer " + os.environ["NEBIUS_API_KEY"]})
            r = json.load(urllib.request.urlopen(req, timeout=180))
            _add(model, r.get("usage", {}), tag)
            return r
        except urllib.error.HTTPError as e:
            msg = e.read()[:300].decode(errors="ignore")
            if e.code in (429, 500, 502, 503, 504, 529) and a < retries - 1: time.sleep(2 ** a * 3); continue
            raise RuntimeError(f"HTTP {e.code}: {msg}")
        except (urllib.error.URLError, TimeoutError) as e:
            if a < retries - 1: time.sleep(2 ** a * 3); continue
            raise
