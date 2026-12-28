"""Allowlisted JSON output. Never serialize the whole review state or model prose."""

from dataclasses import asdict

from models import Finding, ReviewState, Severity
from policy_engine import PolicyMode, evaluate_policy


def _finding_summary(finding: Finding, verified: bool) -> dict:
    # Even a valid response can echo source, credentials or private reasoning.
    # Preserve full findings in memory for inspection, not in persistent output.
    category = finding.category.casefold()
    if category not in {
        "logic", "correctness", "regression", "security", "performance", "reliability",
        "compatibility", "error handling", "data loss", "concurrency", "validation",
    }:
        category = "other"
    return {
        "file": finding.file, "line": finding.line, "severity": finding.severity,
        "category": category, "verified": verified,
    }


def generate_report(
    state: ReviewState, mode: PolicyMode = PolicyMode.ADVISORY,
    threshold: Severity = Severity.HIGH, *,
    independently_verified: frozenset[Finding] = frozenset(),
) -> dict:
    decision = evaluate_policy(
        state, mode, threshold, independently_verified=independently_verified,
    )
    covered = state.fully_reviewed_files
    eligible = {item.change.path for item in state.prioritized_changes if not item.change.skip_reason}
    return {
        "review_id": state.review_id,
        "repository": asdict(state.repository),
        "policy_sha": state.policy_sha,
        "model": state.model,
        "outcome": decision.outcome,
        "exit_code": decision.exit_code,
        "policy": asdict(decision),
        "findings": [_finding_summary(finding, finding in independently_verified)
                     for finding in state.findings],
        "unresolved_observations": len(state.linked_observations),
        "reviewed_files": sorted(covered),
        "failed_files": sorted(eligible - covered),
        "excluded_files": dict(state.delivery.excluded),
        "coverage": {
            "delivery_complete": state.delivery.complete,
            "review_complete": state.review_complete,
            "exhausted": state.delivery.exhausted,
            "delivered": [asdict(part) for part in state.delivery.emitted],
            "blocked": [asdict(part) for part in state.delivery.blocked],
            "reviewed": [asdict(part) for part in state.reviewed_fragments],
            "failed": [asdict(part) for part in state.failed_fragments],
        },
        "tokens": {
            "estimated_prompt_tokens": state.estimated_input_tokens,
            "prompt_eval_count": state.input_tokens,
            "eval_count": state.output_tokens,
            "missing_usage_attempts": sum(a.prompt_eval_count is None for a in state.attempts),
            "retry_count": sum(a.number > 1 for a in state.attempts),
            "attempts": [asdict(attempt) for attempt in state.attempts],
        },
        "duration_seconds": state.duration_seconds,
    }
