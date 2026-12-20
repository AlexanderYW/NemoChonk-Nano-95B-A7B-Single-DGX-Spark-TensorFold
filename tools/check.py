#!/usr/bin/env python3
"""Verify lossless serving correctness against a running NemoChonk-Nano-95B TensorFold server.

Checks:
  1. Drafted greedy replies match {"draft": false} token-for-token (prose, code, reasoning).
  2. Concurrent greedy replies match their solo runs.
  3. Tool calling returns valid structured JSON arguments.
  4. Warm prompt-cache resume matches a fresh cold run.

Usage:
  python3 tools/check.py [--url http://127.0.0.1:8888] [--max-tokens 64]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import urllib.error
import urllib.request


def post_json(url: str, path: str, payload: dict, timeout: int = 180) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_model(url: str) -> str:
    with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        return data["data"][0]["id"]


def chat(url: str, model: str, messages: list[dict], max_tokens: int, draft: bool | None = None, **extra) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "top_p": 1.0,
        "top_k": 0,
    }
    if draft is not None:
        body["draft"] = draft
    body.update(extra)
    return post_json(url, "/v1/chat/completions", body)


def text_of(resp: dict) -> str:
    msg = resp["choices"][0]["message"]
    return (msg.get("content") or "") + (msg.get("reasoning_content") or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    model = get_model(args.url)
    print(f"Checking {model} at {args.url} (max_tokens={args.max_tokens})")

    prompts = {
        "prose": [{"role": "user", "content": "Explain why unified memory helps large MoE inference in two concise sentences."}],
        "code": [{"role": "user", "content": "Write a Python function `lru_cache_get(cache, key)` using OrderedDict. Code only."}],
        "reasoning": [{"role": "user", "content": "If a train travels 180 km in 2.5 hours, what is its average speed in m/s? Show the steps briefly."}],
    }

    failures = 0

    # 1. Drafted == serial ("draft": false)
    solo_drafted: dict[str, str] = {}
    for name, msgs in prompts.items():
        r_plain = chat(args.url, model, msgs, args.max_tokens, draft=False)
        r_draft = chat(args.url, model, msgs, args.max_tokens, draft=True)
        t_plain = text_of(r_plain)
        t_draft = text_of(r_draft)
        solo_drafted[name] = t_draft
        ok = t_plain == t_draft
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] exact parity ({name}): drafted == draft:false")
        if not ok:
            failures += 1
            print(f"    plain:   {t_plain[:160]!r}")
            print(f"    drafted: {t_draft[:160]!r}")

    # 2. Concurrent == solo
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        futs = {name: ex.submit(chat, args.url, model, msgs, args.max_tokens, True) for name, msgs in prompts.items()}
        for name, fut in futs.items():
            t_conc = text_of(fut.result())
            ok = t_conc == solo_drafted[name]
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] concurrency parity ({name}): concurrent == solo")
            if not ok:
                failures += 1
                print(f"    solo: {solo_drafted[name][:160]!r}")
                print(f"    conc: {t_conc[:160]!r}")

    # 3. Tool call structured JSON check
    tool_resp = chat(
        args.url,
        model,
        [{"role": "user", "content": "Get the weather in Copenhagen and Tokyo using the tool."}],
        128,
        tools=[{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }],
    )
    tcs = tool_resp["choices"][0]["message"].get("tool_calls") or []
    tool_ok = bool(tcs) and all(isinstance(json.loads(tc["function"]["arguments"]), dict) for tc in tcs)
    print(f"  [{'PASS' if tool_ok else 'FAIL'}] tool call JSON ({len(tcs)} call(s))")
    if not tool_ok:
        failures += 1

    # 4. Warm prompt cache resume == cold
    prefix = "Reference context: " + " ".join(f"item-{i}=value-{i*3}" for i in range(120))
    msgs_cache = [{"role": "user", "content": f"{prefix}\n\nWhat is the value of item-42? Answer in one short sentence."}]
    r_cold = chat(args.url, model, msgs_cache, 32, draft=True)
    r_warm = chat(args.url, model, msgs_cache, 32, draft=True)
    cache_ok = text_of(r_cold) == text_of(r_warm)
    print(f"  [{'PASS' if cache_ok else 'FAIL'}] prompt-cache parity: warm == cold")
    if not cache_ok:
        failures += 1

    print(f"\nResult: {'ALL PASSED' if failures == 0 else f'{failures} FAILURE(S)'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urllib.error.URLError as exc:
        print(f"ERROR: could not reach server: {exc}", file=sys.stderr)
        sys.exit(2)
