"""Local benchmark entrypoint for the Python facade."""

from __future__ import annotations

import argparse
import statistics
from time import perf_counter

from mojoserve import InferenceServer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--backend", default="auto")
    args = parser.parse_args()

    server = InferenceServer.from_model(args.model, backend=args.backend)
    latencies: list[float] = []
    payload = {"input": [1, 2, 3, 4]}
    started = perf_counter()
    for _ in range(args.requests):
        latencies.append(server.predict(payload)["latency_ms"])
    elapsed = perf_counter() - started

    print(
        {
            "backend": server.backend.name,
            "requests": args.requests,
            "mean_latency_ms": statistics.fmean(latencies),
            "throughput_rps": args.requests / elapsed,
        }
    )


if __name__ == "__main__":
    main()

