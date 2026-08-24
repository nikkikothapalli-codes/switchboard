"""Command line entry points.

    switchboard serve                 run the gateway
    switchboard validate [policy]     parse and check a routing policy
    switchboard bench --n 200         drive synthetic traffic and report savings
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time

from .config import get_settings
from .errors import SwitchboardError
from .router.rules import load_policy


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="switchboard")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="run the gateway")
    serve.add_argument("--host", default=None)
    serve.add_argument("--port", type=int, default=None)
    serve.add_argument("--reload", action="store_true")

    validate = sub.add_parser("validate", help="validate a routing policy")
    validate.add_argument("path", nargs="?", default=None)

    bench = sub.add_parser("bench", help="drive synthetic traffic through the router")
    bench.add_argument("--n", type=int, default=200)
    bench.add_argument("--duplicate-rate", type=float, default=0.4)
    bench.add_argument("--config", default=None)

    args = parser.parse_args(argv)
    settings = get_settings()

    if args.command == "serve":
        import uvicorn

        uvicorn.run(
            "switchboard.main:app",
            factory=True,
            host=args.host or settings.host,
            port=args.port or settings.port,
            reload=args.reload,
            log_config=None,
        )
        return 0

    if args.command == "validate":
        path = args.path or settings.config_path
        try:
            policy = load_policy(path)
        except SwitchboardError as exc:
            print(f"invalid: {exc.message}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "valid": True,
                    "path": str(path),
                    "providers": [p.name for p in policy.providers],
                    "routes": [
                        {"name": r.name, "targets": r.targets} for r in policy.routes
                    ],
                    "api_keys": [k.name for k in policy.api_keys],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "bench":
        return asyncio.run(_bench(args))

    return 1  # pragma: no cover


PROMPTS = [
    "How do I rotate the API keys for the billing service?",
    "What is our retention policy for customer support transcripts?",
    "Summarise the deploy runbook for the payments cluster.",
    "Which team owns the ingestion pipeline?",
    "How do I request a staging database snapshot?",
]

# Variants a naive exact-match cache would miss but a semantic one should catch.
VARIANTS = [
    lambda p: p,
    lambda p: f"{p} Thanks!",
    lambda p: f"hey — {p}",
    lambda p: p.upper(),
    lambda p: f"  {p}  ",
    lambda p: f"Quick question: {p}",
]


async def _bench(args) -> int:
    from .bootstrap import build_runtime
    from .schemas import ChatRequest, Message

    settings = get_settings()
    if args.config:
        settings = settings.model_copy(update={"config_path": args.config})
    runtime = await build_runtime(settings)
    gateway = runtime.gateway
    key = gateway.policy.api_keys[0].key if gateway.policy.api_keys else None

    hits = latencies = 0
    latencies_ms: list[float] = []
    errors = 0
    started = time.perf_counter()

    for i in range(args.n):
        base = random.choice(PROMPTS)
        text = (
            random.choice(VARIANTS)(base)
            if random.random() < args.duplicate_rate
            else f"{base} (case {i})"
        )
        request = ChatRequest(
            model="gpt-4o-mini",
            messages=[Message(role="user", content=text)],
            temperature=0,
        )
        try:
            result = await gateway.complete(request, api_key=key)
        except SwitchboardError as exc:
            errors += 1
            print(f"  error: {exc.message}", file=sys.stderr)
            continue
        hits += result.decision.cache == "hit"
        latencies_ms.append(result.decision.latency_ms)
        latencies += 1

    elapsed = time.perf_counter() - started
    summary = gateway.stats.summary()
    print(
        json.dumps(
            {
                "requests": args.n,
                "errors": errors,
                "wall_clock_s": round(elapsed, 2),
                "cache_hit_rate": round(hits / latencies, 4) if latencies else 0.0,
                "avg_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2)
                if latencies_ms
                else 0.0,
                "cost_usd": summary["cost_usd"],
                "cost_saved_usd": summary["cost_saved_usd"],
                "embedder": gateway.cache.embedder.name,
            },
            indent=2,
        )
    )
    await runtime.aclose()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
