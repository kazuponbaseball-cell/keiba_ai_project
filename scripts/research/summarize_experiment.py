from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scope_contract import strict_json_loads  # noqa: E402


def default_root() -> Path:
    return Path(__file__).resolve().parents[2]


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def resolve_from_root(root: Path, value: Path) -> Path:
    return value if value.is_absolute() else root / value


def load_events(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    events: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                event = strict_json_loads(raw, source=f"{path}:{line_number}")
            except ValueError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}: {exc}") from exc
            if not isinstance(event, dict):
                raise ValueError(f"registry event at {path}:{line_number} is not an object")
            if not isinstance(event.get("experiment_id"), str) or not isinstance(event.get("status"), str):
                raise ValueError(f"registry event at {path}:{line_number} lacks experiment_id/status")
            event = dict(event)
            event["_registry_line"] = line_number
            events.append(event)
    return events


def md(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        text = "true" if value else "false"
    else:
        text = str(value)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", "<br>")


def artifact_text(event: dict[str, Any]) -> str:
    artifacts = event.get("artifacts", [])
    if not isinstance(artifacts, list):
        return md(artifacts)
    return "<br>".join(md(item) for item in artifacts)


def gate_result_text(event: dict[str, Any]) -> str:
    if event.get("gate_kind") == "data_acquisition_v1":
        return "synthetic preparation only"
    if event.get("gate_kind") == "infrastructure_safety_v1":
        evaluation = event.get("gate_evaluation")
        passed = evaluation.get("passed") if isinstance(evaluation, dict) else False
        return f"infrastructure_safety_v1:{'pass' if passed is True else 'fail'}"
    return md(event.get("score_total"))


def render_summary(events: list[dict[str, Any]], registry_path: Path, experiment_id: str | None) -> str:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        if experiment_id is None or event["experiment_id"] == experiment_id:
            grouped[event["experiment_id"]].append(event)

    lines = [
        "# Research Experiment Registry Summary",
        "",
        f"- Generated at (UTC): `{utc_now()}`",
        f"- Registry: `{registry_path}`",
        f"- Filter: `{experiment_id}`" if experiment_id else "- Filter: all experiments",
        "- GitHub trust: repository `kazuponbaseball-cell/keiba_ai_project`, branch `main`; current-main ancestry and base-commit APPROVERS are verified remotely",
        "- Legacy ROI real-data execution: fail-closed until a separately merged, versioned ROI run contract binds execution kind",
        "- Infrastructure execution: synthetic-only; real data and shadow transition are always prohibited",
        "- Preparation: only `APPROVED_TO_PREPARE` / `PREPARING`; synthetic fixtures only",
        "- Approval comments: prepare/run/shadow grant IDs are registry-wide single-use; edit, deletion, or reuse fails closed",
        "- Production / merge / BUY approval: always false and outside this registry's authority",
        "",
    ]
    if not grouped:
        lines.extend(["No matching registry events.", ""])
        return "\n".join(lines)

    lines.extend(
        [
            "## Latest state",
            "",
            "| Experiment | Status | Score / gate | Prepare approval | Run approval | Shadow approval | Real data allowed | Updated (UTC) | Events |",
            "|---|---|---:|---|---|---|---|---|---:|",
        ]
    )
    for key in sorted(grouped):
        history = grouped[key]
        latest = history[-1]
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{md(key)}`",
                    f"`{md(latest.get('status'))}`",
                    md(gate_result_text(latest)),
                    md(latest.get("human_prepare_approval_recorded", False)),
                    md(latest.get("human_run_approval_recorded", False)),
                    md(latest.get("human_shadow_approval_recorded", False)),
                    md(latest.get("real_data_execution_allowed", False)),
                    md(latest.get("occurred_at")),
                    str(len(history)),
                ]
            )
            + " |"
        )

    for key in sorted(grouped):
        history = grouped[key]
        latest = history[-1]
        detail_lines = [
                "",
                f"## {md(key)}",
                "",
                f"- Latest status: `{md(latest.get('status'))}`",
        ]
        if latest.get("gate_kind") == "data_acquisition_v1":
            detail_lines.append("- Gate kind: `data_acquisition_v1`; verify merged PREPARING before offline fixture work")
        elif latest.get("gate_kind") == "infrastructure_safety_v1":
            evaluation = latest.get("gate_evaluation")
            checks = evaluation.get("checks", {}) if isinstance(evaluation, dict) else {}
            passed_count = sum(value is True for value in checks.values()) if isinstance(checks, dict) else 0
            detail_lines.extend(
                [
                    "- Gate kind: `infrastructure_safety_v1`",
                    f"- Non-compensating gate passed: `{md(evaluation.get('passed', False) if isinstance(evaluation, dict) else False)}`",
                    f"- Hard checks passed: `{passed_count}/{len(checks) if isinstance(checks, dict) else 0}`",
                    "- Execution profile: `synthetic-only`; shadow transition unsupported",
                ]
            )
        else:
            detail_lines.extend(
                [
                    f"- Score: **{md(latest.get('score_total'))}/{md(latest.get('score_threshold', 75))}**",
                    f"- Score threshold met: `{md(latest.get('score_threshold_met', False))}`",
                ]
            )
        detail_lines.extend(
            [
                f"- Proposal scope digest: `{md(latest.get('proposal_scope_digest'))}`",
                f"- Run scope digest: `{md(latest.get('run_scope_digest'))}`",
                f"- Review digest: `{md(latest.get('review_digest'))}`",
                f"- Human prepare approval recorded: `{md(latest.get('human_prepare_approval_recorded', False))}`",
                f"- Human run approval recorded: `{md(latest.get('human_run_approval_recorded', False))}`",
                f"- Human shadow approval recorded: `{md(latest.get('human_shadow_approval_recorded', False))}`",
                f"- Preparation authorized: `{md(latest.get('preparation_authorized', False))}`",
                f"- Synthetic fixture tests allowed: `{md(latest.get('synthetic_fixture_tests_allowed', False))}`",
                f"- Real-data execution allowed: `{md(latest.get('real_data_execution_allowed', False))}`",
                f"- Autonomous execution allowed: `{md(latest.get('automatic_execution_allowed', False))}`",
                f"- Execution authorized: `{md(latest.get('execution_authorized', False))}`",
                f"- Production approved: `{md(latest.get('production_approved', False))}`",
                f"- Merge approved: `{md(latest.get('merge_approved', False))}`",
                f"- BUY approved: `{md(latest.get('buy_approved', False))}`",
                f"- Formal BUY: `{md(latest.get('formal_buy', False))}`",
                f"- Send order: `{md(latest.get('send_order', False))}`",
                f"- Stake: `{md(latest.get('stake', 0))}`",
                "",
                "### Event history",
                "",
                "| Seq | UTC | Status | Previous | Caller | Score / gate | Approval comment | Proposal digest | Run/review digest | Artifacts | Notes |",
                "|---:|---|---|---|---|---:|---|---|---|---|---|",
            ]
        )
        lines.extend(detail_lines)
        for event in history:
            lines.append(
                "| "
                + " | ".join(
                    [
                        md(event.get("sequence", event.get("_registry_line"))),
                        md(event.get("occurred_at")),
                        f"`{md(event.get('status'))}`",
                        f"`{md(event.get('previous_status'))}`" if event.get("previous_status") else "",
                        md(event.get("actor")),
                        md(gate_result_text(event)),
                        md(
                            event.get("approval_evidence", {}).get("url")
                            if isinstance(event.get("approval_evidence"), dict)
                            else ""
                        ),
                        md(event.get("proposal_scope_digest")),
                        md(event.get("run_scope_digest") or event.get("review_digest")),
                        artifact_text(event),
                        md(event.get("notes")),
                    ]
                )
                + " |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Render append-only Level-3 registry history and latest state as Markdown."
    )
    parser.add_argument("--experiment-id", default=None, help="Optional exact experiment identifier filter.")
    parser.add_argument("--root", type=Path, default=default_root(), help="Repository root.")
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("research/REGISTRY.jsonl"),
        help="JSONL registry path, relative to --root unless absolute.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Write Markdown here instead of stdout.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = args.root.resolve()
    registry_path = resolve_from_root(root, args.registry)
    try:
        events = load_events(registry_path)
    except ValueError as exc:
        parser.error(str(exc))
    rendered = render_summary(events, registry_path, args.experiment_id)

    if args.output is None:
        sys.stdout.write(rendered)
        return 0
    output_path = resolve_from_root(root, args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(rendered, encoding="utf-8", newline="\n")
    print(str(output_path))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        sys.stderr.close()
        raise SystemExit(1)
