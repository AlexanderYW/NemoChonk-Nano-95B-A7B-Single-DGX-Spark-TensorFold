#!/usr/bin/env python3
"""Benchmark decode throughput (prose, code, reasoning) and cold prefill (~9k tokens) on a running server.

Usage:
  python3 tools/bench.py [--url http://127.0.0.1:8888] [--api-key ...] [--runs 3] [--max-tokens 256]
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import statistics
import time
import urllib.request


WORKLOADS: list[tuple[str, list[dict], dict]] = [
    ("prose_greedy", [{"role": "user", "content": "Write a concise technical overview of speculative decoding and block-diffusion drafters."}], {"temperature": 0}),
    ("prose_sampled", [{"role": "user", "content": "Write a short atmospheric scene set in a rainy harbor at dawn."}], {"temperature": 1.0, "top_p": 1.0}),
    ("code_python", [{"role": "user", "content": "Implement a thread-safe TTL LRU cache in Python with type annotations."}], {"temperature": 0}),
    ("reasoning", [{"role": "user", "content": "How many 4-digit numbers have strictly increasing digits? Derive the answer step by step."}], {"temperature": 0}),
]


def _auth_headers(api_key: str) -> dict[str, str]:
    key = api_key.split(",", 1)[0].strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


def post_json(url: str, path: str, payload: dict, api_key: str = "", timeout: int = 300) -> tuple[dict, float]:
    req = urllib.request.Request(
        url.rstrip("/") + path,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **_auth_headers(api_key)},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.perf_counter() - t0


def get_model(url: str, api_key: str = "") -> str:
    req = urllib.request.Request(url.rstrip("/") + "/v1/models", headers=_auth_headers(api_key))
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))["data"][0]["id"]


def run_once(url: str, model: str, messages: list[dict], max_tokens: int, extra: dict, api_key: str = "") -> tuple[float, int]:
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "ignore_eos": True}
    body.update(extra)
    data, elapsed = post_json(url, "/v1/chat/completions", body, api_key=api_key)
    toks = data.get("usage", {}).get("completion_tokens", 0)
    tps = data.get("usage", {}).get("tokens_per_second")
    if isinstance(tps, (int, float)) and tps > 0:
        return float(tps), toks
    return (toks / elapsed if elapsed > 0 else 0.0), toks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8888")
    ap.add_argument("--api-key", default=os.environ.get("TENSORFOLD_API_KEY", ""))
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--parallel", type=int, default=4)
    args = ap.parse_args()

    model = get_model(args.url, args.api_key)
    print(f"Benchmarking {model} at {args.url} (runs={args.runs}, max_tokens={args.max_tokens}, parallel={args.parallel})\n")
    print(f"{'Workload':<18} {'1s median tok/s':>16} {f'{args.parallel}s agg tok/s':>16}")
    print("-" * 52)

    for name, msgs, extra in WORKLOADS:
        solo_rates = [run_once(args.url, model, msgs, args.max_tokens, extra, args.api_key)[0] for _ in range(args.runs)]
        solo_med = statistics.median(solo_rates)

        t0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as ex:
            results = list(ex.map(lambda _: run_once(args.url, model, msgs, args.max_tokens, extra, args.api_key), range(args.parallel)))
        wall = time.perf_counter() - t0
        agg = sum(toks for _, toks in results) / wall if wall > 0 else 0.0
        print(f"{name:<18} {solo_med:>16.1f} {agg:>16.1f}")

    # Cold prefill check (~9k tokens)
    nonce = str(int(time.time() * 1000))
    long_text = " ".join(f"tok_{nonce}_{i}" for i in range(1000))
    data, elapsed = post_json(
        args.url,
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": long_text + "\nReply OK."}], "max_tokens": 1, "temperature": 0},
        api_key=args.api_key,
    )
    ptoks = data.get("usage", {}).get("prompt_tokens", 0)
    print(f"\nCold prefill: {ptoks} tokens in {elapsed:.2f}s ({ptoks / elapsed:.0f} tok/s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
