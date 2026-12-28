"""Lazy, order-preserving packing of prioritized Git patches."""

from collections.abc import Iterable, Iterator, Mapping
import json
import re

from context_manager import ContextManager
from exclusions import exclusion_reason
from models import (
    BatchCoverage, ChangeType, FileChange, FilePart, Fragment, PrioritizedChange,
    Priority, ReviewBatch,
)


def _legacy_items(diffs: Mapping[str, str]) -> Iterator[PrioritizedChange]:
    """Keep the original ordered mapping interface for experimental callers."""
    for path, diff in diffs.items():
        # A destination-only mapping has lost the original path. Never try to
        # recover it by parsing quoted, potentially ambiguous patch headers.
        if re.search(r"^(?:rename|copy) (?:from|to) ", diff, re.MULTILINE):
            raise ValueError("Renames and copies require typed changes with both paths.")
        change = FileChange(path, None, ChangeType.MODIFIED, diff, None, None, False, None)
        yield PrioritizedChange(change, 0, Priority.LOW, ())


def _prefix(path: str, links: Mapping[str, str] | None) -> str:
    note = links.get(path, "") if links is not None else ""
    related = f"Related observations (verify): {note}\n" if note else ""
    # Escape control characters in Git paths so they cannot create prompt lines.
    label = json.dumps(path)[1:-1]
    return f"File: {label}\n{related}Diff:\n"


def _fit_end(diff: str, start: int, prefix: str, ctx: ContextManager) -> int:
    """Prefer complete hunks. Split a single oversized hunk only at Git LF boundaries."""
    end = start
    last_hunk = start
    # The first hunk header belongs to the file header preceding it.
    seen_header = start != 0
    while end < len(diff):
        if diff.startswith("@@ ", end):
            if seen_header:
                last_hunk = end
            seen_header = True
        newline = diff.find("\n", end)
        candidate = len(diff) if newline == -1 else newline + 1
        if ctx.remaining(prefix + diff[start:candidate]) < 0:
            return last_hunk if last_hunk > start else end
        end = candidate
    return end


def _first_hunk_end(diff: str) -> int:
    """Include the file header in the first hunk."""
    headers = re.finditer(r"^@@ ", diff, re.MULTILINE)
    next(headers, None)
    second = next(headers, None)
    return second.start() if second else len(diff)


def iter_batches(
    diffs: Iterable[PrioritizedChange] | Mapping[str, str],
    ctx: ContextManager,
    links: Mapping[str, str] | None = None,
    *,
    coverage: BatchCoverage | None = None,
) -> Iterator[ReviewBatch]:
    """Pack in input order. Supply fresh coverage to continue past blocked lines.

    The caller may update links after each yield. Coverage becomes complete only
    after the generator is exhausted and all eligible ranges were emitted.
    Without a ledger, an unbatchable range raises instead of disappearing.
    """
    if coverage is not None and coverage != BatchCoverage():
        raise ValueError("Supply a fresh BatchCoverage for each batch stream.")
    items = _legacy_items(diffs) if isinstance(diffs, Mapping) else diffs
    current: list[FilePart] = []
    text = ""

    def finish() -> ReviewBatch:
        remaining = ctx.remaining(text)
        if remaining < 0:
            raise ValueError("Assembled batch exceeds the input budget.")
        if coverage is not None:
            coverage.emitted.extend(
                Fragment(part.path, part.start, part.start + len(part.diff)) for part in current
            )
        return ReviewBatch(tuple(current), text, remaining)

    def blocked(path: str, start: int, end: int, reason: str) -> None:
        if coverage is None:
            raise ValueError(f"{path}: {reason}")
        coverage.blocked.append(Fragment(path, start, end, reason))

    for item in items:
        change = item.change
        path, diff = change.path, change.diff
        if reason := exclusion_reason(change):
            if coverage is not None:
                coverage.excluded[path] = reason
            continue
        if not diff:
            blocked(path, 0, 0, "Empty eligible patch")
            continue

        start = 0
        while start < len(diff):
            prefix = _prefix(path, links)
            candidate = (text + "\n\n" if current else "") + prefix
            end = _fit_end(diff, start, candidate, ctx)
            # Keep a whole file, or at least its first hunk, intact if a
            # fresh batch has room. Recalculate links after yielding.
            if current and end < len(diff):
                first = _first_hunk_end(diff)
                if (end == start or ctx.remaining(prefix + diff) >= 0
                        or (end < first and ctx.remaining(prefix + diff[:first]) >= 0)):
                    yield finish()
                    current, text = [], ""
                    continue
            if end == start:
                newline = diff.find("\n", start)
                end = len(diff) if newline == -1 else newline + 1
                blocked(path, start, end, "One line plus metadata exceeds the input budget")
                start = end
                continue

            fragment = diff[start:end]
            current.append(FilePart(
                path, fragment, prefix, start, item.priority, item.score, item.reasons,
            ))
            text = candidate + fragment
            start = end
            if start < len(diff):
                yield finish()
                current, text = [], ""

    if current:
        yield finish()
    if coverage is not None:
        coverage.exhausted = True
