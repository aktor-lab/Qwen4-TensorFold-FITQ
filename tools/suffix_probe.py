#!/usr/bin/env python3
"""Compare fresh code with a long verbatim copy on a local TensorFold server.

Read the two 'dflash2 suffix close' lines on the server for suffix-only counters.
See docs/MANUAL_INSTALL.md for launch flags. No packages or model files required here.
"""
import argparse
import difflib
import json

from token_check import get_json


# Distinct lines let us check that the model copied a continuous span of the input.
SOURCE = "LOOKUP = {\n" + "".join(
    f'    "item_{i:04d}": ({i * 13 + 7}, {i * 37 + 5}),\n' for i in range(160)
) + "}"
CASES = (
    ("fresh", "Write a Python LRU cache with type hints, docstrings, and unit tests.", 512),
    ("copy", "Repeat the entire Python file below verbatim. Start with LOOKUP. "
     "No Markdown, explanation, edits or omissions.\n\n" + SOURCE, 1600),
)


def probe(base, model, name, prompt, limit):
    reply = get_json(base + "/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "max_tokens": limit, "chat_template_kwargs": {"enable_thinking": False},
    })
    choice = reply["choices"][0]
    content = choice["message"].get("content")
    if not content or not content.strip():
        raise ValueError(f"{name} returned no visible text")
    runtime = reply["tensorfold"]
    spec = reply["speculative"]
    row = {
        "case": name, "completion_tokens": reply["usage"]["completion_tokens"],
        "finish": choice["finish_reason"], "token_sha256": runtime["token_sha256"],
        "server_decode_tok_s": runtime["tokens_per_second"],
        "tokens_per_round": spec["tokens_per_round"], "acceptance_rate": spec["acceptance_rate"],
    }
    if name == "copy":
        match = difflib.SequenceMatcher(None, SOURCE.splitlines(), content.splitlines(), autojunk=False)
        row["longest_exact_run_lines"] = match.find_longest_match().size
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1", help="base URL ending in /v1")
    base = parser.parse_args().url.rstrip("/")
    try:
        model = get_json(base + "/models")["data"][0]["id"]
        for case in CASES:
            print(json.dumps(probe(base, model, *case)), flush=True)
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        parser.exit(1, f"Check the TensorFold server at {base} and its response: {exc}\n")


if __name__ == "__main__":
    main()
