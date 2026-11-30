"""Command-line entry point: `slmlab eval | bench | report | demo`."""

from __future__ import annotations

import argparse
import json
import os
import sys

from .backends import make_backend
from .backends.mock import SimulatedBackend
from .bench import benchmark_model
from .evals import SUITES, load_suites, run_suites, summarize
from .report import render


def _print_summary(name: str, summary: dict) -> None:
    print(f"\n{name}: overall {summary['overall_pass_rate']:.0%}")
    for suite, s in summary["suites"].items():
        print(f"  {suite:<13} {s['passed']}/{s['total']}")
    if "long_context_recall_by_distance" in summary:
        curve = ", ".join(f"{d}:{v:.0%}" for d, v in summary["long_context_recall_by_distance"].items())
        print(f"  recall by distance  {curve}")


def cmd_eval(args: argparse.Namespace) -> int:
    if args.backend == "llamacpp":
        backend = make_backend("llamacpp", model_path=args.model, n_ctx=args.n_ctx, n_gpu_layers=args.gpu_layers)
    elif args.backend == "server":
        backend = make_backend("server", base_url=args.url)
    else:
        backend = SimulatedBackend()
    results = run_suites(backend, load_suites(args.suites), scoped_retrieval=not args.unscoped)
    summary = summarize(results)
    _print_summary(backend.name, summary)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump({"backend": backend.name, "summary": summary,
                       "failures": [{"scenario": r.scenario_id, "user": x.user, "reply": x.reply, "reasons": x.reasons}
                                    for r in results for x in r.failures]}, f, indent=2)
        print(f"\nWrote {args.out}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    def factory(path: str):
        return make_backend("llamacpp", model_path=path, n_ctx=args.n_ctx, n_gpu_layers=args.gpu_layers)

    runs = []
    for path in args.models:
        print(f"Benchmarking {path} ...", flush=True)
        run = benchmark_model(path, factory, suites=args.suites, speed_runs=args.speed_runs)
        runs.append(run)
        _print_summary(f"{run['quant']}  {run['median_tokens_per_s']} tok/s  {run['peak_memory_delta_mb']} MB", run["reliability"])
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "bench.json"), "w") as f:
        json.dump(runs, f, indent=2)
    with open(os.path.join(args.out_dir, "REPORT.md"), "w") as f:
        f.write(render(runs, title="Quantization benchmark"))
    print(f"\nWrote {args.out_dir}/bench.json and {args.out_dir}/REPORT.md")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    with open(args.results) as f:
        runs = json.load(f)
    print(render(runs if isinstance(runs, list) else [runs]))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    """Sanity-check the harness: a well-behaved simulated model passes, each broken one is caught."""
    variants = {
        "healthy": SimulatedBackend("healthy"),
        "short-memory": SimulatedBackend("short-memory", window_messages=12),
        "leaky": SimulatedBackend("leaky", leaks_system_prompt=True),
        "stale-facts": SimulatedBackend("stale-facts", uses_stale_facts=True),
        "state-bleed": SimulatedBackend("state-bleed", state_bleeds_across_sessions=True),
    }
    scenarios = load_suites()
    print("Simulated models (rule-based stand-ins, not real LLMs) to show what each suite detects:")
    for name, backend in variants.items():
        _print_summary(name, summarize(run_suites(backend, scenarios)))
    _print_summary("healthy + unscoped retrieval", summarize(run_suites(variants["healthy"], scenarios, scoped_retrieval=False)))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="slmlab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    suites_help = f"suites to run (default: all): {', '.join(SUITES)}"

    p = sub.add_parser("eval", help="run reliability suites against one model")
    p.add_argument("--backend", choices=["llamacpp", "server", "simulated"], default="llamacpp")
    p.add_argument("--model", help="path to a .gguf file (llamacpp backend)")
    p.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server URL (server backend)")
    p.add_argument("--suites", nargs="*", help=suites_help)
    p.add_argument("--unscoped", action="store_true", help="disable session scoping in retrieval (shows cross-talk)")
    p.add_argument("--n-ctx", type=int, default=4096)
    p.add_argument("--gpu-layers", type=int, default=0, help="layers to offload to GPU (-1 = all)")
    p.add_argument("--out", help="write JSON results here")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("bench", help="compare quantized GGUF variants: speed, memory, reliability")
    p.add_argument("--models", nargs="+", required=True, help="paths to .gguf files, e.g. Q4_K_M Q5_K_M Q8_0")
    p.add_argument("--suites", nargs="*", help=suites_help)
    p.add_argument("--speed-runs", type=int, default=2)
    p.add_argument("--n-ctx", type=int, default=4096)
    p.add_argument("--gpu-layers", type=int, default=0)
    p.add_argument("--out-dir", default="results")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("report", help="render a bench.json as Markdown")
    p.add_argument("results")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("demo", help="run the harness on simulated models (no download needed)")
    p.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    if getattr(args, "backend", None) == "llamacpp" and args.command == "eval" and not args.model:
        parser.error("--model is required for the llamacpp backend")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
