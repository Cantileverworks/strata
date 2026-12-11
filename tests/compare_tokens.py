"""Compares Strata's token counts with Ollama's for each line of a cases file.

Ollama has no tokenize endpoint, but a raw generate reports prompt_eval_count.
Between cases a prompt with a different first token is sent, so Ollama's prompt
cache cannot shorten the count.

usage: python compare_tokens.py <model-name> <strata-output.txt> <cases.txt>
"""
import json
import sys
import urllib.request


def prompt_tokens(model, text):
    body = json.dumps({
        "model": model, "prompt": text, "raw": True, "stream": False,
        "options": {"num_predict": 1, "temperature": 0},
    }).encode()
    req = urllib.request.Request("http://localhost:11434/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)["prompt_eval_count"]


def main():
    model, ours_path, cases_path = sys.argv[1:4]
    ours = [l.split("\t") for l in open(ours_path, encoding="utf-8").read().splitlines() if l]
    cases = [l for l in open(cases_path, encoding="utf-8").read().splitlines() if l]
    bad = 0
    for (count, rt, ids), line in zip(ours, cases):
        text = line.replace("\\n", "\n").replace("\\t", "\t").replace("\\r", "\r")
        prompt_tokens(model, "~~~ cache breaker ~~~")
        theirs = prompt_tokens(model, text)
        status = "ok" if int(count) == theirs and rt == "ok" else "MISMATCH"
        if status != "ok":
            bad += 1
        print(f"{status:8} strata={count:>3} ollama={theirs:>3}  {line[:60]}")
    print(f"{len(cases) - bad}/{len(cases)} match")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
