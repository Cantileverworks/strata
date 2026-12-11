"""Ollama baseline: prompt and generation speed for a raw prompt.
usage: python ollama_bench.py <model> <prompt-file-or-text> <n_predict> [num_gpu]"""
import json, os, sys, urllib.request
model, prompt, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
if os.path.exists(prompt):
    prompt = open(prompt, encoding="utf-8").read()
prompt = prompt.replace("\n", "\n")
opts = {"num_predict": n, "temperature": 0, "top_k": 1, "repeat_penalty": 1.0, "seed": 1, "num_ctx": 4096}
if len(sys.argv) > 4:
    opts["num_gpu"] = int(sys.argv[4])
def run():
    body = json.dumps({"model": model, "prompt": prompt, "raw": True, "stream": False, "options": opts, "keep_alive": "5m"}).encode()
    return json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"}), timeout=1800))
run()                       # load the model with these options
r = run() if False else None
# a different first token so the prompt cache cannot be reused
opts2 = dict(opts)
body = json.dumps({"model": model, "prompt": "~ " + prompt, "raw": True, "stream": False, "options": opts, "keep_alive": "5m"}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"}), timeout=1800))
pe, pd = r["prompt_eval_count"], r["prompt_eval_duration"] / 1e9
ec, ed = r["eval_count"], r["eval_duration"] / 1e9
print(f"ollama {model} num_gpu={opts.get('num_gpu', 'auto')}: prompt {pe} tok {pe/pd:.1f} tok/s; gen {ec} tok {ec/ed:.2f} tok/s")
