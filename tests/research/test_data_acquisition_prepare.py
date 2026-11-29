import base64
import contextlib
import copy
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from test_experiment_lifecycle import APPROVER, BASE_COMMIT, FakeApprovalProvider, REPOSITORY
from test_registry_jsonl import make_queue

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/research"))
import race_data_acquisition_contract as acquisition
import infrastructure_safety_contract as infrastructure
import update_registry
from scope_contract import canonical_digest, canonical_json_bytes


class AcquisitionProvider(FakeApprovalProvider):
    def __init__(self):
        super().__init__()
        self.files = {}

    def get_file_contents(self, repository, path, ref):
        if path in {"research/REGISTRY.jsonl", "research/APPROVERS.json"}:
            return super().get_file_contents(repository, path, ref)
        content = self.files[ref, path]
        return {"type": "file", "path": path, "encoding": "base64", "sha": "f" * 40,
                "content": base64.b64encode(content).decode("ascii")}


class AcquisitionGovernanceTests(unittest.TestCase):
    case = "DAQ-20990101-001"
    issue = 999
    grant = ("--issue-number", "999", "--approval-comment-id", "700")

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.provider = AcquisitionProvider()
        self.head = self.provider.current_main
        self.registry = self.root / "research/REGISTRY.jsonl"
        self.scope_file = self.root / acquisition.proposal_path(self.case)
        self.scope_file.parent.mkdir(parents=True)
        self.plan_file = self.root / acquisition.plan_path(self.case)
        self.plan_file.parent.mkdir(parents=True)
        plan = b"Invented fixtures; no licensed data.\n"
        self.plan_file.write_bytes(plan)
        self.scope = acquisition.build_proposal(self.case, BASE_COMMIT, self.issue, hashlib.sha256(plan).hexdigest())
        self.scope_file.write_bytes(canonical_json_bytes(self.scope))
        self.digest = canonical_digest(self.scope)
        self.provider.files[self.head, acquisition.proposal_path(self.case)] = self.scope_file.read_bytes()
        self.provider.files[self.head, acquisition.plan_path(self.case)] = plan
        for ref in (BASE_COMMIT, self.head):
            self.provider.files[ref, acquisition.ACTIVATION_PATH] = canonical_json_bytes(acquisition.ACTIVE)
            self.provider.files[ref, acquisition.SCHEMA_PATH] = acquisition.SCHEMA_FILE.read_bytes()
        self.provider.files[self.head, acquisition.G2_POLICY_PATH] = (
            acquisition.SCHEMA_FILE.parents[2] / acquisition.G2_POLICY_PATH
        ).read_bytes()
        self.provider.comments[700] = {
            "id": 700, "html_url": f"https://github.com/{REPOSITORY}/issues/999#issuecomment-700",
            "issue_url": f"https://api.github.com/repos/{REPOSITORY}/issues/999",
            "user": {"login": APPROVER, "type": "User"}, "body": f"APPROVED_TO_PREPARE {self.digest}",
            "created_at": "2099-01-01T00:00:00Z", "updated_at": "2099-01-01T00:00:00Z",
        }

    def command(self, state, *args, case=None):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            update_registry.main([case or self.case, state, "--root", str(self.root), *args],
                                 approval_provider=self.provider)
        return json.loads(stdout.getvalue())

    def merge(self):
        self.provider.registry_content = self.registry.read_bytes()

    def reject(self, state, *args, case=None, reason=None):
        before = self.registry.read_bytes() if self.registry.exists() else b""
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            self.command(state, *args, case=case)
        if reason:
            self.assertIn(reason, stderr.getvalue())
        self.assertEqual(self.registry.read_bytes() if self.registry.exists() else b"", before)

    def propose(self):
        self.command("proposed")
        self.merge()

    def test_pending_is_not_permission_and_check_revalidates_remote_evidence(self):
        self.propose()
        self.reject("approved_to_prepare", "--actor", "human", *self.grant)
        self.reject("approved_to_prepare", "--human-approved", *self.grant)
        self.reject("approved_to_prepare", "--issue-number", "998", "--approval-comment-id", "700")
        approved = self.command("approved_to_prepare", *self.grant)["event"]
        self.assertIs(approved["preparation_authorized"], False)
        self.reject("preparing")
        self.merge()
        self.reject("preparing", "--check-preparation")
        pending = self.command("preparing")["event"]
        self.assertEqual(pending["revalidated_approval_evidence"], [approved["approval_evidence"]])
        self.assertIs(pending["preparation_authorized"], False)
        self.reject("preparing", "--check-preparation")
        self.merge()
        previous = self.registry.read_bytes()
        receipt = self.command("preparing", "--check-preparation")
        self.assertTrue(receipt["synthetic_fixture_tests_allowed"])
        self.assertFalse(receipt["real_data_execution_allowed"])
        self.assertEqual(previous, self.registry.read_bytes())
        self.plan_file.write_bytes(b"changed")
        self.reject("preparing", "--check-preparation")
        self.plan_file.write_bytes(self.provider.files[self.head, acquisition.plan_path(self.case)])
        del self.provider.comments[700]
        self.reject("preparing", "--check-preparation")
        self.command("invalid")
        self.merge()
        self.reject("preparing", "--check-preparation")

    def test_initially_disabled_and_remote_revocation(self):
        disabled = canonical_json_bytes(dict(acquisition.ACTIVE, synthetic_prepare_enabled=False))
        for ref in (BASE_COMMIT, self.head):
            with self.subTest(ref=ref):
                self.provider.files[ref, acquisition.ACTIVATION_PATH] = disabled
                self.reject("proposed")
                self.provider.files[ref, acquisition.ACTIVATION_PATH] = canonical_json_bytes(acquisition.ACTIVE)
        self.propose()
        self.command("approved_to_prepare", *self.grant)
        self.merge()
        self.provider.files[self.head, acquisition.ACTIVATION_PATH] = disabled
        self.reject("preparing")
        self.provider.files[self.head, acquisition.ACTIVATION_PATH] = canonical_json_bytes(acquisition.ACTIVE)
        self.provider.files[self.head, acquisition.G2_POLICY_PATH] = b"{}"
        self.reject("preparing")

    def test_fixed_all_class_profile_and_no_optional_capabilities(self):
        profile = self.scope["profile"]
        self.assertIsNone(profile["ingest_class_filter"])
        self.assertIn("race_condition_code", profile["optional_query_fields"])
        self.assertIn("entry_jockey_code", profile["allowed_columns"])
        self.assertNotIn("odds", profile["allowed_columns"])
        self.assertEqual(profile["records"], ["RA", "SE", "HC", "WC"])
        for key, value in (("race_limit", True), ("race_limit", 2), ("records", ["RA","SE","HC","WC","O1"]),
                           ("live_access", True), ("ingest_class_filter", "701"), ("editable_paths", ["src/train.py"])):
            with self.subTest(key=key):
                tampered = copy.deepcopy(self.scope)
                tampered["profile"][key] = value
                self.scope_file.write_bytes(canonical_json_bytes(tampered))
                self.reject("proposed")
        self.scope_file.write_bytes(canonical_json_bytes(self.scope))
        self.reject("proposed", "--queue-file", "research/other.json")
        self.propose()
        self.provider.files[self.head, acquisition.plan_path(self.case)] += b"altered"
        self.reject("approved_to_prepare", *self.grant)

    def test_execution_and_edited_comment_are_rejected(self):
        self.propose()
        self.provider.comments[700]["updated_at"] = "2099-01-02T00:00:00Z"
        self.reject("approved_to_prepare", *self.grant)
        self.provider.comments[700]["updated_at"] = self.provider.comments[700]["created_at"]
        self.command("approved_to_prepare", *self.grant)
        self.merge()
        self.command("preparing")
        self.merge()
        for status in ("run_approval_required","approved_to_run","running","review_required","approved_for_shadow"):
            self.reject(status)
        for mode in ("synthetic","real-data"):
            self.reject("running", "--execution-kind", mode)
        self.reject("preparing", "--check-preparation", "--execution-kind", "real-data")

    def test_infrastructure_case_cannot_edit_acquisition_trust_roots(self):
        root = acquisition.SCHEMA_FILE.parents[2]
        policy, _ = infrastructure.load_gate_policy(root / "research/INFRASTRUCTURE_GATE.json")
        for path in (acquisition.ACTIVATION_PATH, acquisition.SCHEMA_PATH,
                     "scripts/research/race_data_acquisition_contract.py", "scripts/research/update_registry.py"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                infrastructure.validate_changed_path(path, policy)

    def mixed_proposals(self):
        ordinary_id = "EXP-20990101-888"
        queue = json.loads(make_queue(self.root, ordinary_id).read_text(encoding="utf-8"))
        self.propose()
        self.command("proposed", case=ordinary_id)
        self.merge()
        return ordinary_id, queue["proposal_scope_digest"]

    def test_ordinary_writer_cannot_reuse_acquisition_grant(self):
        ordinary_id, ordinary_digest = self.mixed_proposals()
        self.command("approved_to_prepare", *self.grant)
        self.merge()
        self.provider.comments[700]["body"] = f"APPROVED_TO_PREPARE {ordinary_digest}"
        self.reject("approved_to_prepare", *self.grant, case=ordinary_id, reason="already used")

    def test_acquisition_writer_cannot_reuse_ordinary_grant(self):
        ordinary_id, ordinary_digest = self.mixed_proposals()
        self.provider.comments[700]["body"] = f"APPROVED_TO_PREPARE {ordinary_digest}"
        self.command("approved_to_prepare", *self.grant, case=ordinary_id)
        self.merge()
        self.provider.comments[700]["body"] = f"APPROVED_TO_PREPARE {self.digest}"
        self.reject("approved_to_prepare", *self.grant, reason="already used")


if __name__ == "__main__":
    unittest.main()
