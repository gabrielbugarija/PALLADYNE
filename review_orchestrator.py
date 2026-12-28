"""Sequential reviews over a single pair of immutable Git endpoints."""

import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from batch_manager import iter_batches
from change_detector import ChangeDetector
from config import MAX_LINK_TOKENS
from context_manager import ContextManager
from git_client import GitClient
from models import (
    Attempt, BatchResult, Fragment, LinkedObservation, ReviewBatch, ReviewState, Severity,
)
from ollama_client import InferenceError, OllamaClient
from priority_manager import prioritize_changes
from repo_profiler import profile_repository
from review_response import SYSTEM_PROMPT, parse_review


def _links(
    observations: list[LinkedObservation], ctx: ContextManager, limit: int,
) -> dict[str, str]:
    """Prefer recent whole notes. All unresolved observations remain in state."""
    selected = {}
    remaining = limit
    for note in reversed(observations):
        encoded = json.dumps(note.observation)
        cost = ctx.count_tokens(encoded + "\n")
        if cost <= remaining:
            previous = selected.get(note.file)
            selected[note.file] = f"{previous}\n{encoded}" if previous else encoded
            remaining -= cost
    return selected


def _consolidate(state: ReviewState) -> None:
    levels = list(Severity)
    unique = {}
    for finding in state.findings:
        key = (finding.file, finding.line, finding.category.casefold(), finding.title.casefold())
        if key not in unique or levels.index(finding.severity) < levels.index(unique[key].severity):
            unique[key] = finding
    state.findings = list(unique.values())


class ReviewOrchestrator:
    """Passing an OllamaClient explicitly opts in to inference."""

    def __init__(
        self, client: OllamaClient | None = None, *, context: ContextManager | None = None,
        max_retries: int = 2, max_link_tokens: int = MAX_LINK_TOKENS,
    ) -> None:
        if type(max_retries) is not int or not 0 <= max_retries <= 10:
            raise ValueError("Retries must be an integer from 0 to 10.")
        if type(max_link_tokens) is not int or max_link_tokens < 0:
            raise ValueError("Invalid linked observation budget.")
        self.client = client
        self.ctx = context or ContextManager(SYSTEM_PROMPT)
        self.max_retries = max_retries
        self.max_link_tokens = max_link_tokens

    def _infer(
        self, state: ReviewState, batch: ReviewBatch, number: int, eligible: set[str],
    ) -> BatchResult | None:
        if self.client is None:
            return None
        estimate = self.ctx.context_window - self.ctx.max_output_tokens - batch.remaining_tokens
        for attempt in range(1, self.max_retries + 2):
            prompt = output = error = result = None
            try:
                response = self.client.review(batch.text, self.ctx)
                prompt = response["prompt_eval_count"]
                output = response["eval_count"]
                result = parse_review(response["message"]["content"], batch, eligible)
            except InferenceError as exc:
                prompt, output, error = exc.prompt, exc.output, str(exc)
            except ValueError:
                error = "Invalid structured review"
            state.attempts.append(Attempt(number, attempt, estimate, prompt, output, error))
            if result is not None:
                return result
        return None

    def review(
        self, repo: str | Path, base: str, head: str, *, policy_revision: str | None = None,
    ) -> ReviewState:
        started = perf_counter()
        git = GitClient(repo)
        detector = ChangeDetector(git, base, head, policy_revision=policy_revision)
        profile = profile_repository(git, detector.repository, policy_revision=detector.policy_sha)
        ranked = prioritize_changes(detector.detect_changes(), profile)
        state = ReviewState(
            str(uuid4()), detector.repository, detector.policy_sha,
            self.client.model if self.client else None, ranked,
        )
        eligible = {item.change.path for item in ranked if not item.change.skip_reason}
        links: dict[str, str] = {}
        batches = iter_batches(ranked, self.ctx, links, coverage=state.delivery)
        for number, batch in enumerate(batches, start=1):
            result = self._infer(state, batch, number, eligible)
            reason = None
            if result is None:
                reason = state.attempts[-1].error if self.client else "Inference disabled"
            for part in batch.parts:
                fragment = Fragment(part.path, part.start, part.start + len(part.diff), reason)
                if result is None:
                    state.failed_fragments.append(fragment)
                else:
                    state.reviewed_fragments.append(fragment)

            if result is not None:
                state.findings.extend(result.findings)
                for note in result.linked_observations:
                    if note not in state.linked_observations:
                        state.linked_observations.append(note)
                links.clear()
                links.update(_links(state.linked_observations, self.ctx, self.max_link_tokens))

        _consolidate(state)
        state.duration_seconds = perf_counter() - started
        return state
