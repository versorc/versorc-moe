#!/usr/bin/env python3
"""Versorc Autonomous Client Harness (Zero external dependencies).

Sends OpenAI-compatible chat completion requests to the local or remote
VersorC server and prints response latency, tokens per second, and output.
"""
import argparse
import json
import os
import sys
import time
import urllib.request

def main():
    parser = argparse.ArgumentParser(description="VersorC Client Harness")
    parser.add_argument(
        "--url",
        default=os.environ.get("VERSORC_URL", "http://127.0.0.1:11435/v1/chat/completions"),
        help="Target endpoint URL (default: http://127.0.0.1:11435/v1/chat/completions)",
    )
    parser.add_argument(
        "--model",
        default="versorc-active",
        help="Model identifier (default: versorc-active)",
    )
    parser.add_argument(
        "--prompt",
        default="Analyze the performance difference between AVX2 fused dot products and standard dequantization loops.",
        help="Prompt message content",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=128,
        help="Maximum completion tokens (default: 128)",
    )
    args = parser.parse_args()

    payload = {
        "model": args.model,
        "messages": [
            {"role": "user", "content": args.prompt}
        ],
        "max_tokens": args.max_tokens,
    }

    t0 = time.perf_counter()
    req = urllib.request.Request(
        args.url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(req) as resp:
            duration = time.perf_counter() - t0
            data = json.loads(resp.read().decode("utf-8"))
            reply = data["choices"][0]["message"]["content"]
            tok_s = data.get("tokens_per_second", 0.0)
            print(f"\n[VersorC Response ({duration * 1000.0:.1f} ms | {tok_s:.1f} tok/s)]:\n{reply}\n")
    except Exception as e:
        print(f"[Error connecting to VersorC at {args.url}]: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
