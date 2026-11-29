"""Closed proposal profile for the one-race, synthetic-only preparation gate."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from typing import Any

from github_approval import (
    DEFAULT_REPOSITORY, GitHubApprovalProvider, fetch_github_file_at_commit, verify_github_file_at_commit,
)
from infrastructure_safety_contract import reject_linked_repository_path
from scope_contract import (
    FULL_GIT_SHA, FULL_SHA256, canonical_digest, canonical_json_bytes,
    canonical_json_text, sha256_file, strict_json_load, strict_json_loads,
)

GATE_KIND = "data_acquisition_v1"
EVENT_VERSION = "data_acquisition_prepare_event_v1"
SCHEMA_PATH = "research/schemas/race_data_acquisition_proposal_v1.schema.json"
ACTIVATION_PATH = "research/DATA_ACQUISITION_V1_ACTIVATION.json"
G2_POLICY_PATH = "research/REGISTERED_NONPROMOTION_DIAGNOSTIC_V1.json"
SCHEMA_FILE = Path(__file__).resolve().parents[2] / SCHEMA_PATH
CASE_ID = re.compile(r"DAQ-[0-9]{8}-[0-9]{3}")
STATUSES = {"proposed", "approved_to_prepare", "preparing", "invalid"}
ACTIVE = {
    "gate_kind": GATE_KIND,
    "synthetic_prepare_enabled": True,
    "real_data_execution_allowed": False,
    "registry_authority": "github_main_registry_v1",
    "fixture_environment": "offline_no_JV_Link_no_real_data_mounts",
}
DENIALS = {
    "preparation_authorized": False, "synthetic_fixture_tests_allowed": False,
    "real_data_execution_allowed": False, "execution_authorized": False,
    "automatic_execution_allowed": False, "formal_buy": False, "send_order": False, "stake": 0,
}


def proposal_path(case_id: str) -> str:
    return f"research/scopes/{case_id}.proposal.json"


def plan_path(case_id: str) -> str:
    return f"research/drafts/{case_id}.fixture-plan.md"


def build_proposal(case_id: str, base: str, issue: int, plan_sha: str) -> dict[str, Any]:
    if not CASE_ID.fullmatch(case_id):
        raise ValueError("expected a new DAQ-YYYYMMDD-NNN identifier")
    if not isinstance(base, str) or not FULL_GIT_SHA.fullmatch(base):
        raise ValueError("base_commit must be a full lowercase git SHA")
    if type(issue) is not int or issue < 1:
        raise ValueError("issue_number must be a positive integer")
    if not isinstance(plan_sha, str) or not FULL_SHA256.fullmatch(plan_sha):
        raise ValueError("fixture_plan_sha256 must be a full lowercase SHA-256")
    raw_schema = SCHEMA_FILE.read_bytes()
    schema = strict_json_loads(raw_schema.decode("utf-8"), source=SCHEMA_PATH)
    scope = {name: field["const"] for name, field in schema["properties"].items() if "const" in field}
    return {
        **scope,
        "experiment_id": case_id,
        "base_commit": base,
        "issue_number": issue,
        "fixture_plan_sha256": plan_sha,
        "schema_sha256": hashlib.sha256(raw_schema).hexdigest(),
    }


def load_scope(root: Path, case_id: str) -> dict[str, Any]:
    path = root / proposal_path(case_id)
    reject_linked_repository_path(root, path, "acquisition proposal")
    scope = strict_json_load(path)
    if not isinstance(scope, dict):
        raise ValueError("invalid acquisition proposal")
    expected = build_proposal(case_id, scope.get("base_commit"), scope.get("issue_number"),
                              scope.get("fixture_plan_sha256"))
    if canonical_json_bytes(expected) != canonical_json_bytes(scope):
        raise ValueError("scope differs from the closed synthetic one-race acquisition profile")
    return scope


def check_local_plan(root: Path, scope: dict) -> None:
    path = root / plan_path(scope["experiment_id"])
    reject_linked_repository_path(root, path, "acquisition fixture plan")
    if not path.is_file() or sha256_file(path) != scope["fixture_plan_sha256"]:
        raise ValueError("local synthetic fixture plan missing or changed")


def verify_gate(provider: GitHubApprovalProvider, scope: dict, head: str, *, status: str) -> dict:
    """Resolve activation at BOTH immutable refs. A branch-local switch has no effect."""
    content, ledger_evidence = fetch_github_file_at_commit(
        provider=provider, repository=DEFAULT_REPOSITORY, path=G2_POLICY_PATH, ref=head,
    )
    control = strict_json_loads(content.decode("utf-8"), source=G2_POLICY_PATH)
    cutover = control.get("activation_contract") if isinstance(control, dict) else None
    cutover_flags = ("lane_activated", "external_g2_configured", "cutover_receipt_present")
    if (
        not isinstance(cutover, dict)
        or control.get("gate_kind") != "registered_nonpromotion_diagnostic_v1"
        or control.get("authority") is not False
        or any(cutover.get(flag) is not False for flag in cutover_flags)
    ):
        raise ValueError("shared ledger cutover unknown or in progress; acquisition writer fenced")
    evidence = {"ledger_authority": ledger_evidence}
    if status == "invalid":
        return evidence  # Revocations can be recorded while the preparation gate is disabled.
    for ref in dict.fromkeys((scope["base_commit"], head)):
        content, activation = fetch_github_file_at_commit(
            provider=provider, repository=DEFAULT_REPOSITORY, path=ACTIVATION_PATH, ref=ref,
        )
        state = strict_json_loads(content.decode("utf-8"), source=ACTIVATION_PATH)
        if canonical_json_bytes(state) != canonical_json_bytes(ACTIVE):
            raise ValueError("synthetic acquisition preparation is not active on GitHub")
        _, schema = verify_github_file_at_commit(
            provider=provider, repository=DEFAULT_REPOSITORY, path=SCHEMA_PATH, ref=ref,
            expected_content_sha256=scope["schema_sha256"],
        )
        evidence[ref] = {"activation": activation, "schema": schema}

    if status != "proposed":
        case_id = scope["experiment_id"]
        content, _ = fetch_github_file_at_commit(
            provider=provider, repository=DEFAULT_REPOSITORY, path=proposal_path(case_id), ref=head,
        )
        if canonical_digest(strict_json_loads(content.decode("utf-8"))) != canonical_digest(scope):
            raise ValueError("acquisition scope differs from current main")
        verify_github_file_at_commit(
            provider=provider, repository=DEFAULT_REPOSITORY, path=plan_path(case_id), ref=head,
            expected_content_sha256=scope["fixture_plan_sha256"],
        )
    return evidence


def validate_event(event: dict) -> None:
    case_id = event["experiment_id"]
    if not (CASE_ID.fullmatch(case_id) and event.get("gate_kind") == GATE_KIND
            and event.get("schema_version") == EVENT_VERSION and event.get("status") in STATUSES):
        raise ValueError("invalid acquisition event identity, kind, version or transition")
    if canonical_json_bytes({k: event.get(k) for k in DENIALS}) != canonical_json_bytes(DENIALS):
        raise ValueError("acquisition registry event cannot grant authority")
    fields = set(DENIALS) | {
        "schema_version", "gate_kind", "experiment_id", "event_id", "sequence", "status",
        "previous_status", "previous_event_id", "occurred_at", "actor", "proposal_scope_digest",
        "github_trust_evidence", "main_registry_evidence", "gate_policy_evidence",
        "approval_evidence", "revalidated_approval_evidence", "human_prepare_approval_recorded",
    }
    if fields != event.keys():
        raise ValueError("unexpected acquisition event fields")
    status = event["status"]
    if not FULL_SHA256.fullmatch(str(event.get("proposal_scope_digest", ""))):
        raise ValueError("invalid acquisition event scope digest")
    grant = event.get("approval_evidence")
    if status == "approved_to_prepare":
        if not isinstance(grant, dict) or grant.get("created_at") != grant.get("updated_at"):
            raise ValueError("acquisition requires the original unedited prepare grant")
    elif grant is not None:
        raise ValueError("unexpected acquisition grant evidence")
    revalidated = event.get("revalidated_approval_evidence")
    if not isinstance(revalidated, list) or len(revalidated) != int(status == "preparing"):
        raise ValueError("invalid acquisition prior-grant evidence")
    if status != "invalid" and not event.get("gate_policy_evidence"):
        raise ValueError("missing acquisition activation evidence")


def main() -> None:
    parser = argparse.ArgumentParser(description="Print a proposal only; no grant, ledger write or execution.")
    parser.add_argument("experiment_id")
    parser.add_argument("--base-commit", required=True)
    parser.add_argument("--issue-number", required=True, type=int)
    parser.add_argument("--fixture-plan-sha256", required=True)
    args = parser.parse_args()
    try:
        proposal = build_proposal(args.experiment_id, args.base_commit, args.issue_number,
                                  args.fixture_plan_sha256)
    except ValueError as exc:
        parser.error(str(exc))
    print(canonical_json_text(proposal))


if __name__ == "__main__":
    main()
