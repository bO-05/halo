"""Fallback OpenAI-compatible server on plain transformers (+peft) for images without vLLM (the Halo training image has none).
Serves the base model as "base" and, with --adapter, the same weights + LoRA as "tuned". Requests are micro-batched (left padded)
so a 4B model on one H100 keeps ~32 sequences in flight. Native Qwen3 tool calls (<tool_call>{json}</tool_call>) are parsed into
`tool_calls`, like vLLM's hermes parser. Sampling seeds are per batch (not per request), so T>0 runs are repeatable only as a batch.
  python indo_toolcall/eval/hf_server.py --model Qwen/Qwen3-4B-Instruct-2507 --adapter /path/to/adapter --port 8000"""
import argparse, json, queue, re, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOOL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
Q = queue.Queue(); STATE = {}

def parse_calls(text):
    calls = []
    for m in TOOL_RE.finditer(text):
        try: obj = json.loads(m.group(1))
        except Exception: continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try: args = json.loads(args)
            except Exception: args = {}
        calls.append({"id": f"call_{uuid.uuid4().hex[:10]}", "type": "function", "function": {"name": obj.get("name"), "arguments": json.dumps(args, ensure_ascii=False)}})
    return calls

def render(req):
    msgs = json.loads(json.dumps(req["messages"]))
    for m in msgs:  # the Qwen template wants dict arguments
        if m.get("content") is None: m["content"] = ""
        for c in m.get("tool_calls") or []:
            a = c["function"].get("arguments")
            if isinstance(a, str):
                try: c["function"]["arguments"] = json.loads(a)
                except Exception: c["function"]["arguments"] = {}
    kw = {"tools": req["tools"]} if req.get("tools") else {}
    return STATE["tok"].apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)

def run_batch(batch):
    import torch
    tok, model = STATE["tok"], STATE["model"]
    prompts = [render(r["req"]) for r in batch]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    sampled = any(float(r["req"].get("temperature") or 0) > 0 for r in batch)
    kw = dict(max_new_tokens=max(int(r["req"].get("max_tokens") or 700) for r in batch), do_sample=sampled, pad_token_id=tok.pad_token_id)
    if sampled:
        kw["temperature"] = max(float(r["req"].get("temperature") or 0) for r in batch); kw["top_p"] = 1.0; kw["top_k"] = 0
        seed = batch[0]["req"].get("seed")
        if seed is not None: torch.manual_seed(int(seed))
    use_base = batch[0]["req"].get("model") == "base" and STATE["has_adapter"]
    with torch.no_grad():
        if use_base:
            with model.disable_adapter(): out = model.generate(**enc, **kw)
        else: out = model.generate(**enc, **kw)
    for i, r in enumerate(batch):
        text = tok.decode(out[i][enc["input_ids"].shape[1]:], skip_special_tokens=False)
        text = re.sub(r"<\|im_end\|>.*|<\|endoftext\|>.*", "", text, flags=re.S).strip()
        calls = parse_calls(text)
        msg = {"role": "assistant", "content": text if not calls else TOOL_RE.sub("", text).strip()}
        if calls: msg["tool_calls"] = calls
        r["res"] = msg; r["ev"].set()

def worker(maxb, wait):
    while True:
        first = Q.get(); batch = [first]; t0 = time.time()
        while len(batch) < maxb and time.time() - t0 < wait:
            try: batch.append(Q.get(timeout=wait))
            except queue.Empty: break
        groups = {}
        for r in batch:
            q = r["req"]; groups.setdefault((q.get("model"), float(q.get("temperature") or 0) > 0), []).append(r)
        for g in groups.values():
            try: run_batch(g)
            except Exception as e:
                import traceback; tb = traceback.format_exc(); print(tb, flush=True)
                for r in g: r["err"] = (str(e) + tb[-600:]); r["ev"].set()

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _json(self, code, obj):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path.startswith(("/health", "/v1/models")): self._json(200, {"status": "ok", "data": [{"id": n, "object": "model"} for n in STATE["names"]]})
        else: self._json(404, {"error": "not found"})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
        if not self.path.endswith("/chat/completions"): return self._json(404, {"error": "not found"})
        r = {"req": body, "ev": threading.Event()}; Q.put(r); r["ev"].wait(1800)
        if "err" in r or "res" not in r: return self._json(500, {"error": r.get("err", "timeout")})
        fin = "tool_calls" if r["res"].get("tool_calls") else "stop"
        self._json(200, {"id": "chatcmpl-" + uuid.uuid4().hex[:8], "object": "chat.completion", "model": body.get("model"), "choices": [{"index": 0, "message": r["res"], "finish_reason": fin}]})

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507"); ap.add_argument("--adapter", default="")
    ap.add_argument("--port", type=int, default=8000); ap.add_argument("--max-batch", type=int, default=32); ap.add_argument("--batch-wait", type=float, default=0.03)
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model, padding_side="left")
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev)
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter)
    STATE.update(tok=tok, model=model.eval(), has_adapter=bool(a.adapter), names=["base"] + (["tuned"] if a.adapter else []))
    threading.Thread(target=worker, args=(a.max_batch, a.batch_wait), daemon=True).start()
    print("ready", STATE["names"], dev, flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()
