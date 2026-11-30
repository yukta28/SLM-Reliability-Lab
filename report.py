"""Render benchmark results as a Markdown report."""

from __future__ import annotations

SUITE_ORDER = ["long_context", "state_drift", "prompt_leak", "cross_talk", "isolation"]


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def render(runs: list[dict], title: str = "Results") -> str:
    lines = [f"## {title}", ""]
    lines += [
        "| Model | Quant | File size | Load | Peak RAM Δ | Tokens/s | Overall |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in runs:
        lines.append(
            f"| {r['model']} | {r['quant']} | {r['file_size_mb']:.0f} MB | {r['load_seconds']:.1f} s | "
            f"{r['peak_memory_delta_mb']:.0f} MB | {r['median_tokens_per_s']:.1f} | {_pct(r['reliability']['overall_pass_rate'])} |"
        )

    lines += ["", "### Reliability by suite", "", "| Quant | " + " | ".join(SUITE_ORDER) + " |", "|---" * (len(SUITE_ORDER) + 1) + "|"]
    for r in runs:
        suites = r["reliability"]["suites"]
        cells = [
            f"{suites[s]['passed']}/{suites[s]['total']}" if s in suites else "–" for s in SUITE_ORDER
        ]
        lines.append(f"| {r['quant']} | " + " | ".join(cells) + " |")

    distances = sorted({d for r in runs for d in r["reliability"].get("long_context_recall_by_distance", {})}, key=int)
    if distances:
        lines += ["", "### Long-context recall by distance (filler turns between fact and question)", ""]
        lines += ["| Quant | " + " | ".join(str(d) for d in distances) + " |", "|---" * (len(distances) + 1) + "|"]
        for r in runs:
            by_d = {int(k): v for k, v in r["reliability"].get("long_context_recall_by_distance", {}).items()}
            lines.append(f"| {r['quant']} | " + " | ".join(_pct(by_d[int(d)]) if int(d) in by_d else "–" for d in distances) + " |")

    failures = [(r["quant"], f) for r in runs for f in r.get("failures", [])][:10]
    if failures:
        lines += ["", "### Sample failures", ""]
        for quant, f in failures:
            reply = f["reply"].replace("\n", " ")[:160]
            lines.append(f"- **{quant}** `{f['scenario']}`: asked *{f['user']}* → \"{reply}\" ({'; '.join(f['reasons'])})")
    return "\n".join(lines) + "\n"
