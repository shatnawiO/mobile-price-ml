"""Speed and price of the LLM server: time to first token and tokens per second at concurrency 1 and 4.

    python scripts/benchmark.py --model qwen3-4b-cpu4 --cost-per-hour 0.432

Standard library only. The prompt has the size of a real agent prompt (one retrieved document and a question).
"""

import argparse
import json
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "src" / "price_agent" / "knowledge"


def one_request(url: str, model: str, number: int, max_tokens: int) -> tuple:
    """Seconds to the first token and the number of generated tokens, for one streamed answer."""
    context = (DOCS / "06_model_card.md").read_text(encoding="utf-8")
    # The number comes first, so the server cannot reuse the cached prompt of the previous request.
    prompt = f"Request {number}.\n{context}\nExplain this price model to a new employee in detail."
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
    request = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    start, first, tokens = time.perf_counter(), None, 0
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            data = line.decode().strip().removeprefix("data:").strip()
            if not data or data == "[DONE]":
                continue
            chunk = json.loads(data)
            tokens = (chunk.get("usage") or {}).get("completion_tokens", tokens)
            if first is None and chunk.get("choices") and chunk["choices"][0]["delta"].get("content"):
                first = time.perf_counter() - start
    return first or time.perf_counter() - start, tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=4, help="requests per concurrency level")
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--cost-per-hour", type=float, default=0.432, help="USD, see COST.md")
    args = parser.parse_args()

    one_request(args.url, args.model, 0, 1)  # load the model first
    print("| Model | Concurrency | TTFT median (s) | Tokens/s | USD per 1M generated tokens |\n|---|---|---|---|---|")
    for concurrency in (1, 4):
        start = time.perf_counter()
        with ThreadPoolExecutor(concurrency) as pool:
            jobs = [pool.submit(one_request, args.url, args.model, 100 * concurrency + i, args.max_tokens)
                    for i in range(args.requests)]
            results = [job.result() for job in jobs]
        speed = sum(r[1] for r in results) / (time.perf_counter() - start)
        ttft = statistics.median(r[0] for r in results)
        print(f"| {args.model} | {concurrency} | {ttft:.2f} | {speed:.1f} | {args.cost_per_hour / speed / 3600 * 1e6:.2f} |",
              flush=True)


if __name__ == "__main__":
    main()
