from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import re

from context_manager import ContextManager


@dataclass(frozen=True)
class FilePart:
    """Represents an entire file diff or a fragment of one."""

    path: str
    diff: str
    prefix: str


@dataclass(frozen=True)
class ReviewBatch:
    """Represents a complete batch ready for LLM inference."""

    parts: tuple[FilePart, ...]
    text: str
    remaining_tokens: int


def _render(parts: list[FilePart]) -> str:
    """Combine file metadata and diffs into a single string."""

    return "\n\n".join(
        part.prefix + part.diff
        for part in parts
    )


def _split_file(
    path: str,
    diff: str,
    prefix: str,
    ctx: ContextManager
) -> Iterator[FilePart]:
    """
    Split oversized file diffs into smaller fragments.

    Prioritize complete Git hunks before falling back
    to individual lines.
    """

    # Identify the starting position of each Git diff hunk
    starts = [
        match.start()
        for match in re.finditer(
            r"^@@+ ", diff, re.MULTILINE
        )
    ]

    # Preserve the file header alongside the first hunk
    boundaries = [0, *starts[1:], len(diff)]

    for start, end in zip(boundaries, boundaries[1:]):

        hunk = diff[start:end]

        # Keep the entire hunk if it fits
        if ctx.remaining(prefix + hunk) >= 0:
            yield FilePart(path, hunk, prefix)
            continue

        # Extract the hunk header for continuation fragments
        header = next(
            (
                line for line in hunk.splitlines()
                if line.startswith("@@")
            ),
            ""
        )

        label = prefix
        chunk = ""

        # Split oversized hunks by complete lines
        for line in hunk.splitlines(keepends=True):

            if ctx.remaining(label + chunk + line) < 0:

                # Return the current fragment
                if chunk:
                    yield FilePart(path, chunk, label)

                    label = (
                        prefix
                        + f"[continued {header[:80]}]\n"
                    )

                    chunk = ""

                # A single line exceeds our available capacity
                if ctx.remaining(label + line) < 0:
                    raise ValueError(
                        f"{path}: one line plus metadata "
                        "exceeds the input budget. "
                        "Shorten linked notes or review "
                        "this file separately."
                    )

            chunk += line

        # Return any remaining fragment
        if chunk:
            yield FilePart(path, chunk, label)


def iter_batches(
    diffs: Mapping[str, str],
    ctx: ContextManager,
    links: Mapping[str, str] | None = None,
) -> Iterator[ReviewBatch]:
    """
    Generate review batches according to available
    context capacity.

    Preserve file ordering and prioritize complete files.

    Linked observations can be updated by the orchestrator
    between iterations, allowing earlier reviews to influence
    subsequent batches.
    """

    def prefix_for(path: str) -> str:
        """Construct file metadata and retrieve linked context."""

        note = (
            links.get(path, "")
            if links is not None
            else ""
        )

        context = (
            f"Related observations (verify): {note}\n"
            if note
            else ""
        )

        return f"File: {path}\n{context}Diff:\n"

    def finish(parts: list[FilePart]) -> ReviewBatch:
        """Finalize and validate a completed review batch."""

        text = _render(parts)
        remaining = ctx.remaining(text)

        if remaining < 0:
            raise ValueError(
                "Assembled batch exceeds the input budget."
            )

        return ReviewBatch(
            parts=tuple(parts),
            text=text,
            remaining_tokens=remaining
        )

    # Initialize the current batch
    current: list[FilePart] = []

    for path, diff in diffs.items():

        # Skip empty file changes
        if not diff:
            continue

        # Construct the candidate file
        part = FilePart(
            path=path,
            diff=diff,
            prefix=prefix_for(path)
        )

        # Determine whether the candidate fits
        # alongside the existing files
        if current and ctx.remaining(
            _render([*current, part])
        ) < 0:

            # Deliver the completed batch
            yield finish(current)

            # Initialize a new batch
            current = []

            # Retrieve any newly generated linked observations
            # after the orchestrator finishes its review
            part = FilePart(
                path=path,
                diff=diff,
                prefix=prefix_for(path)
            )

        # Add the complete file if it fits independently
        if ctx.remaining(part.prefix + diff) >= 0:
            current.append(part)
            continue

        # Handle files that exceed the input budget
        for fragment in _split_file(
            path,
            diff,
            part.prefix,
            ctx
        ):

            # Check whether the fragment fits
            # within the current batch
            if current and ctx.remaining(
                _render([*current, fragment])
            ) < 0:

                yield finish(current)
                current = []

            current.append(fragment)

    # Deliver the final batch
    if current:
        yield finish(current)
