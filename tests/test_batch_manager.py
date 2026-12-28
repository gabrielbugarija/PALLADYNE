from dataclasses import replace
from types import GeneratorType

import pytest

from batch_manager import iter_batches
from context_manager import ContextManager, calculate_available_tokens
from models import (
    BatchCoverage, ChangeType, FileChange, Fragment, PrioritizedChange, Priority,
)
from priority_manager import prioritize_changes


def item(path="a", diff="x\n"):
    change = FileChange(path, None, ChangeType.MODIFIED, diff, 1, 0, False, None)
    return PrioritizedChange(change, 90, Priority.CRITICAL, ("important",))


def budget(available):
    return ContextManager("S", context_window=available + 4, max_output_tokens=2,
                          overhead_tokens=1)


def test_exact_capacity_and_one_token_overflow():
    text = "File: a\nDiff:\né\n"
    ctx = budget(len(text.encode()))
    batch, = iter_batches([item(diff="é\n")], ctx)
    assert batch.text == text and batch.remaining_tokens == 0
    assert ctx.remaining(text + "!") == -1
    with pytest.raises(ValueError, match="exceeds"):
        list(iter_batches([item(diff="é!\n")], ctx))
    with pytest.raises(ValueError):
        calculate_available_tokens(-1, 0, 0)
    with pytest.raises(ValueError):
        ContextManager("", count_tokens=lambda _: -1)


def test_lazy_mixed_priority_lossless_and_no_double_counting():
    files = [item("readme.md").change, item("auth.py").change]
    ranked = prioritize_changes(files)
    note = {"auth.py": "verify"}
    requested = []

    def changes():
        for change in ranked:
            requested.append(change)
            yield change

    ctx = budget(200)
    coverage = BatchCoverage()
    stream = iter_batches(changes(), ctx, note, coverage=coverage)
    assert isinstance(stream, GeneratorType)
    assert not requested and not coverage.complete
    batch = next(stream)
    assert not coverage.complete
    assert list(stream) == [] and coverage.complete
    assert [part.path for part in batch.parts] == ["auth.py", "readme.md"]
    assert [part.priority for part in batch.parts] == [Priority.HIGH, Priority.LOW]
    assert batch.parts[0].reasons == ranked[0].reasons
    assert batch.parts[0].score == ranked[0].score
    assert batch.text.count("File:") == 2 and batch.text.count("verify): verify") == 1
    assert batch.remaining_tokens == ctx.remaining(batch.text)
    assert coverage.emitted == [Fragment("auth.py", 0, 2), Fragment("readme.md", 0, 2)]


def test_next_fit_preserves_whole_files_and_refreshes_notes():
    links = {}
    ctx = budget(80)
    stream = iter_batches([item("a", "x" * 40), item("b", "y\n" * 12)], ctx, links)
    assert [p.path for p in next(stream).parts] == ["a"]
    links["b"] = "fresh"
    last, = stream
    assert last.parts[0].diff == "y\n" * 12
    assert "fresh" in last.text
    assert last.remaining_tokens == ctx.remaining(last.text)


def test_oversized_file_prefers_complete_hunks():
    first = "diff --git a/a b/a\n@@ -1 +1 @@\n-hello\n+world\n"
    second = "@@ -20 +20 @@\n-old\n+new\n"
    ctx = budget(len("File: a\nDiff:\n") + len(first) + 15)
    batches = list(iter_batches([item(diff=first + second)], ctx))
    assert [b.parts[0].diff for b in batches] == [first, second]


def test_partial_batch_does_not_break_a_hunk_that_fits_fresh():
    first = "@@ -1 +1 @@\n" + "-old\n+new\n" * 4
    second = "@@ -20 +20 @@\n" + "-old\n+new\n" * 4
    files = [item("x", "x" * 20), item("y", first + second)]
    batches = list(iter_batches(files, budget(80)))
    assert [p.diff for b in batches for p in b.parts] == ["x" * 20, first, second]


@pytest.mark.parametrize("operation", ["rename", "copy"])
def test_destination_only_mapping_rejects_missing_original_paths(operation):
    diff = f"diff --git a/.env b/safe\n{operation} from .env\n{operation} to safe\n"
    with pytest.raises(ValueError, match="both paths"):
        list(iter_batches({"safe": diff}, budget(100)))


def test_continuations_refresh_links_and_reconstruct_original_bytes():
    diff = "header\r\n@@ -1 +1 @@\n" + "+abc\rdef\r\n" * 30 + "last"
    links = {}
    coverage = BatchCoverage()
    ctx = budget(80)
    stream = iter_batches([item(diff=diff)], ctx, links, coverage=coverage)
    first = next(stream)
    assert not coverage.exhausted and len(coverage.emitted) == 1
    links["a"] = "watch"
    rest = list(stream)
    assert rest and all(b.text.count("watch") == 1 for b in rest)
    batches = [first, *rest]
    assert all(ctx.remaining(b.text) == b.remaining_tokens >= 0 for b in batches)
    assert all(b.parts[0].diff.endswith("\n") for b in batches[:-1])
    assert "".join(p.diff for b in batches for p in b.parts) == diff
    assert coverage.complete and len(coverage.emitted) == len(batches)
    assert [diff[r.start:r.end] for r in coverage.emitted] == [
        b.parts[0].diff for b in batches
    ]


def test_unfit_line_recorded_and_later_low_priority_work_is_packed():
    huge = "x" * 100 + "\n"
    high = item(diff="ok\n" + huge + "tail\n")
    low = replace(item("low", "last"), score=0, priority=Priority.LOW)
    coverage = BatchCoverage()
    batches = list(iter_batches([high, low], budget(48), coverage=coverage))
    assert coverage.exhausted and not coverage.complete
    failed, = coverage.blocked
    assert failed.path == "a" and failed.reason
    assert high.change.diff[failed.start:failed.end] == huge
    assert [p.diff for b in batches for p in b.parts] == ["ok\n", "tail\n", "last"]
    assert coverage.emitted[-1] == Fragment("low", 0, 4)
    with pytest.raises(ValueError, match="fresh"):
        list(iter_batches([], budget(48), coverage=coverage))


def test_early_stop_and_empty_eligible_patch_are_incomplete():
    coverage = BatchCoverage()
    stream = iter_batches([item(diff="x\n" * 30)], budget(30), coverage=coverage)
    next(stream)
    stream.close()
    assert not coverage.complete and not coverage.exhausted
    coverage = BatchCoverage()
    assert list(iter_batches([item(diff="")], budget(30), coverage=coverage)) == []
    assert coverage.exhausted and not coverage.complete and coverage.blocked


def test_defensive_exclusions_even_if_priority_step_is_bypassed():
    forged = item("innocent", "SECRET")
    forged = replace(forged, change=replace(
        forged.change, old_path=".env", status=ChangeType.RENAMED,
    ))
    coverage = BatchCoverage()
    assert list(iter_batches([forged], budget(100), coverage=coverage)) == []
    assert coverage.excluded["innocent"] and coverage.complete
    batch, = iter_batches({".env": "SECRET", "ok": "safe"}, budget(100))
    assert batch.text == "File: ok\nDiff:\nsafe"
