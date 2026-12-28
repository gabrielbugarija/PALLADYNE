"""Cumulative Git change detection and a source-free JSON metadata preview."""

import argparse
from collections.abc import Iterator
from dataclasses import asdict
import json

from git_client import GitClient, GitError
from models import ChangeType, FileChange


def _patches(output: bytes, start: int) -> Iterator[bytes]:
    # Hunk lines have prefixes. Only a flush-left header starts another patch.
    # Slice one file at a time instead of copying the entire diff into a list.
    if not output.startswith(b"diff --git ", start):
        raise GitError("Missing Git patch header.")
    while (boundary := output.find(b"\ndiff --git ", start)) != -1:
        yield output[start:boundary + 1]
        start = boundary + 1
    yield output[start:]


def _parse_diff(output: bytes) -> list[FileChange]:
    if not output:
        return []

    # Git emits all raw records, then all numstat records, then unified patches.
    # Paths can contain tabs and newlines. Never recover them from patch headers.
    boundary = output.find(b"\0\0")
    if boundary < 0:
        raise GitError("Missing Git patch section.")
    fields = iter(output[:boundary].split(b"\0"))
    records = []
    header = next(fields)
    while header.startswith(b":"):
        old_mode, new_mode, _, _, code = header[1:].split()
        status = ChangeType(chr(code[0]))
        old_path = next(fields) if status in (ChangeType.RENAMED, ChangeType.COPIED) else None
        path = next(fields)
        records.append((status, old_path, path, b"160000" in (old_mode, new_mode)))
        header = next(fields)

    patches = _patches(output, boundary + 2)
    changes = []
    for i, (status, old_path, path, submodule) in enumerate(records):
        stat = header if i == 0 else next(fields)
        added, deleted, stat_path = stat.split(b"\t", 2)
        if old_path is not None:
            if stat_path or next(fields) != old_path:
                raise GitError("Mismatched Git rename/copy statistics.")
            stat_path = next(fields)
        if stat_path != path:
            raise GitError("Mismatched Git file statistics.")

        patch = next(patches)
        if status == ChangeType.TYPE_CHANGED:
            # One raw record, but Git renders deletion and creation separately.
            patch += next(patches)
        binary = added == deleted == b"-" or b"\0" in patch
        reason = None
        diff = ""
        if submodule:
            reason = "Submodule pointer"
        elif binary:
            reason = "Binary file"
        else:
            try:
                diff = patch.decode("utf-8")
            except UnicodeDecodeError:
                reason = "Non-UTF-8 patch"

        changes.append(FileChange(
            path=path.decode("utf-8", "surrogateescape"),
            old_path=old_path.decode("utf-8", "surrogateescape") if old_path else None,
            status=status,
            diff=diff,
            additions=None if binary else int(added),
            deletions=None if binary else int(deleted),
            is_binary=binary,
            skip_reason=reason,
        ))

    if not records or next(fields, None) is not None or next(patches, None) is not None:
        raise GitError("Unexpected extra Git records.")
    return changes


class ChangeDetector:
    """Resolve the supplied pair once and compare their trees directly."""

    def __init__(
        self, client: GitClient, base: str, head: str, *, policy_revision: str | None = None,
    ) -> None:
        self.client = client
        self.repository = client.repository_metadata(base, head)
        self.policy_sha = (
            client.resolve_commit(policy_revision) if policy_revision is not None
            else self.repository.base_sha if self.repository.base_sha.strip("0") else None
        )

    def detect_changes(self, *, context_lines: int = 3) -> list[FileChange]:
        output = self.client.diff_tree(self.repository, context_lines, self.policy_sha)
        try:
            return _parse_diff(output)
        except (ValueError, StopIteration, IndexError) as exc:
            raise GitError("Invalid or incomplete Git diff output.") from exc


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=".", help="Local worktree or subdirectory")
    parser.add_argument("--base", required=True, help="Base SHA or full-width zeros for a new ref")
    parser.add_argument("--head", required=True, help="Head SHA")
    parser.add_argument("--context-lines", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30, help="Seconds per Git command")
    args = parser.parse_args()
    try:
        client = GitClient(args.repo, timeout=args.timeout)
        detector = ChangeDetector(client, args.base, args.head)
        changes = detector.detect_changes(context_lines=args.context_lines)
    except (GitError, ValueError) as exc:
        parser.error(str(exc))

    preview = []
    for change in changes:
        record = asdict(change)
        del record["diff"]
        record["status"] = change.status.name
        preview.append(record)
    print(json.dumps({"repository": asdict(detector.repository), "changes": preview}, indent=2))


if __name__ == "__main__":
    main()
