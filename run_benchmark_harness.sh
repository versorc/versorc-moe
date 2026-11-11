#!/usr/bin/env bash
set -euo pipefail
PORT="${1:-11434}"
echo "================================================================="
echo "  VersorC Latency & Throughput Benchmark Harness"
echo "  Target: http://127.0.0.1:${PORT}/v1/chat/completions"
echo "================================================================="

curl -s -X POST "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "versorc-active",
    "messages": [{"role": "user", "content": "Explain sparse Mixture-of-Experts routing in 2 sentences."}],
    "max_tokens": 64
  }' | jq .
