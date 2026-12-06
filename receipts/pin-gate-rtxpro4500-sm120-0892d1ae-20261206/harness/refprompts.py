#!/usr/bin/env python3
"""Internal run pin gate (Lasse / Maxrio9 and Niklas Lenz / Nipale-ai, equal co-authors): reference-prompt outputs.

Sends, one at a time and greedy, the fixed prompts of
  - the launcher's tools/token_check.py (private recipe repo feat/launcher-on-release-source f5a9ae8f):
    6 prompts, max_tokens 128, server-default thinking, exactly as token_check.py sends them;
  - aktor-verify 0.1.6 (wheel sha256 00d94e84...) AVP-1 with the 4.00/5.00/6.00 manifest request
    (chat_template_kwargs.enable_thinking=false, thinking "off"): warm-up (64), decode code and prose (256),
    8 sanity prompts (64), seed 42. The 8K prefill prompt carries a random nonce and is not included.
and records the integer output token IDs (return_token_ids). Compare with compare_ref.py.
  refprompts.py --url http://127.0.0.1:PORT/v1 --out X.json
"""
import argparse, json, sys, time, urllib.request

TOKEN_CHECK = {
    "code": "Write a Python function that merges two sorted lists into one sorted list, with a docstring and two doctests.",
    "prose": "Explain to a curious teenager how a refrigerator moves heat from inside to outside. Use one paragraph.",
    "structured": "Return only JSON: an array of three objects with keys city, country and population for European capitals.",
    "math": "A train leaves at 9:40 and arrives at 13:05. How long is the trip in minutes? Show the steps briefly.",
    "multilingual": "Translate into German and French: 'The meeting is moved to Thursday afternoon because of the holiday.'",
    "tools": "List the shell commands to create a Python virtual environment, activate it and install requests, one per line.",
}


def av_prompts(avdir):
    sys.path.insert(0, avdir)
    from aktor_verify import avp1, sanity  # noqa: E402
    out = [("av/warmup", "Count from 1 to 100, separated by spaces.", 64)]
    out += [(f"av/decode_{w}", avp1.PROMPTS[w], avp1.DECODE_TOKENS) for w in ("code", "prose")]
    out += [(f"av/sanity_{c['id']}", c["prompt"], 64) for c in sanity.CHECKS]
    return out


def post(base, body):
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--avdir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    base = a.url.rstrip("/")
    with urllib.request.urlopen(base + "/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    jobs = [(f"tc/{k}", p, 128, {}) for k, p in TOKEN_CHECK.items()]
    jobs += [(n, p, m, {"seed": 42, "chat_template_kwargs": {"enable_thinking": False}}) for n, p, m in av_prompts(a.avdir)]
    rows = {}
    for name, prompt, mt, extra in jobs:
        body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": mt,
                "temperature": 0, "return_token_ids": True, **extra}
        t0 = time.time()
        r = post(base, body)
        ids = (r.get("tensorfold") or {}).get("token_ids")
        if ids is None:
            for v in r.values():
                if isinstance(v, dict) and "token_ids" in v:
                    ids = v["token_ids"]
        msg = r["choices"][0].get("message") or {}
        rows[name] = {"max_tokens": mt, "ids": ids, "n_ids": len(ids or []), "finish": r["choices"][0].get("finish_reason"),
                      "prompt_tokens": (r.get("usage") or {}).get("prompt_tokens"),
                      "text": msg.get("content") or "", "reasoning_text": msg.get("reasoning_content") or "",
                      "wall_s": round(time.time() - t0, 3)}
        print(name, rows[name]["n_ids"], rows[name]["finish"], flush=True)
        assert ids is not None, name
    json.dump({"model": model, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
