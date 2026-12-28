"""Run a PALLADYNE review and write a source-free JSON report to stdout."""

import argparse
import json

from git_client import BranchDeletedError, GitError, GitUnavailableError, RevisionError
from models import Severity
from policy_engine import Outcome, PolicyMode
from report_generator import generate_report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".")
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--policy-revision", help="Explicitly trusted commit SHA (default: base)")
    parser.add_argument("--mode", choices=list(PolicyMode), default=PolicyMode.ADVISORY)
    parser.add_argument("--threshold", choices=list(Severity), default=Severity.HIGH)
    parser.add_argument("--infer", action="store_true", help="Opt in to local Ollama inference")
    args = parser.parse_args()
    try:
        # Configuration is read at import time. Map invalid environment values to exit 2.
        from ollama_client import OllamaClient
        from review_orchestrator import ReviewOrchestrator

        engine = ReviewOrchestrator(OllamaClient() if args.infer else None)
        state = engine.review(args.repo, args.base, args.head, policy_revision=args.policy_revision)
        report = generate_report(state, PolicyMode(args.mode), Severity(args.threshold))
    except GitUnavailableError:
        report = {"exit_code": 3, "error": "Git unavailable or timed out."}
    except BranchDeletedError:
        report = {"exit_code": 2, "error": "Branch deletion has no reviewable head."}
    except RevisionError:
        report = {"exit_code": 2, "error": "Invalid or unavailable local revision."}
    except GitError:
        report = {"exit_code": 2, "error": "Invalid repository or unavailable Git objects."}
    except ValueError:
        report = {"exit_code": 2, "error": "Invalid review configuration or input."}
    if "error" in report:
        report["outcome"] = Outcome.INCOMPLETE
    print(json.dumps(report, indent=2, allow_nan=False))
    return report["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
