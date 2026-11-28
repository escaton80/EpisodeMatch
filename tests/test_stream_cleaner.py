"""Tests for StreamCleaner._swap backup rotation and cleanup target safety.

Audit B2 (backup rotation) + audit v0.12.1 batch 3 (3.1 generation-preserving
rotation, 3.2 exclusive remux target, 3.3 --no-subtitles on empty keep-list).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from episodematch.core.exceptions import StreamCleanError
from episodematch.core.models import StreamInfo, StreamType
from episodematch.postprocess import stream_cleaner as stream_cleaner_module
from episodematch.postprocess.stream_cleaner import CleanupPlan, StreamCleaner


class TestSwapBackupRotation:
    def test_swap_preserves_previous_backup(self, tmp_path: Path) -> None:
        original = tmp_path / "episode.mkv"
        original.write_bytes(b"current state")
        backup = tmp_path / "episode.mkv.bak"
        backup.write_bytes(b"previous backup")
        remuxed = tmp_path / "episode.mkv.clean.mkv"
        remuxed.write_bytes(b"clean state")

        StreamCleaner._swap(original, remuxed)

        # generation contract: .bak = state before THIS swap, older states are
        # shifted into numbered .bak.N generations — nothing is ever deleted
        assert original.read_bytes() == b"clean state"
        assert backup.read_bytes() == b"current state"
        assert (tmp_path / "episode.mkv.bak.1").read_bytes() == b"previous backup"

    def test_second_swap_rotates_without_destroying_backups(self, tmp_path: Path) -> None:
        original = tmp_path / "episode.mkv"
        original.write_bytes(b"state A")
        remuxed1 = tmp_path / "r1.mkv"
        remuxed1.write_bytes(b"state B")

        StreamCleaner._swap(original, remuxed1)
        # after swap 1: original = B, .bak = A
        assert original.read_bytes() == b"state B"
        assert (tmp_path / "episode.mkv.bak").read_bytes() == b"state A"

        remuxed2 = tmp_path / "r2.mkv"
        remuxed2.write_bytes(b"state C")
        StreamCleaner._swap(original, remuxed2)

        # after swap 2: original = C, .bak = B, .bak.1 = A -- nothing destroyed
        assert original.read_bytes() == b"state C"
        assert (tmp_path / "episode.mkv.bak").read_bytes() == b"state B"
        assert (tmp_path / "episode.mkv.bak.1").read_bytes() == b"state A"


# ---------------------------------------------------------------------------
# Audit v0.12.1 batch 3 — data-loss protection
# ---------------------------------------------------------------------------


def _audio(index: int) -> StreamInfo:
    return StreamInfo(index=index, stream_type=StreamType.AUDIO, codec_name="dts", language="eng")


def _subtitle(index: int) -> StreamInfo:
    return StreamInfo(index=index, stream_type=StreamType.SUBTITLE, codec_name="hdmv_pgs_subtitle", language="ger")


def _cleanup_plan(original: Path, *, forced_only_no_match: bool = False) -> CleanupPlan:
    """A plan that removes one audio track; subtitle handling per scenario."""
    if forced_only_no_match:
        return CleanupPlan(
            file_path=original,
            keep_audio_indices=[0],
            remove_audio=[_audio(1)],
            keep_subtitle_indices=[],  # forced-only scan found NO forced track
            remove_subtitles=[_subtitle(2), _subtitle(3)],
        )
    return CleanupPlan(
        file_path=original,
        keep_audio_indices=[0],
        remove_audio=[_audio(1)],
        keep_subtitle_indices=[2, 3],
        remove_subtitles=[],
    )


class _FakeMkvmerge:
    """Records every remux command; writes the output file on success."""

    def __init__(self, tmp_path: Path, *, exit_code: int = 0) -> None:
        self.commands: list[list[str]] = []
        self._tmp = tmp_path
        self._exit_code = exit_code

    def __call__(self, command: list, **kwargs) -> subprocess.CompletedProcess:
        argv = [str(part) for part in command]
        self.commands.append(argv)
        if argv[0].endswith("-J"):
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")
        if self._exit_code == 0:
            out = argv[argv.index("-o") + 1]
            Path(out).write_bytes(b"REMUXED")
        return subprocess.CompletedProcess(command, self._exit_code, stdout="", stderr="err" if self._exit_code else "")


class TestSwapGenerationsPreserveHistory:
    """Audit 3.1: repeated swaps must never delete an older backup — the
    previous code destroyed .bak.old on the THIRD swap, permanently losing the
    original pre-cleanup state."""

    def test_three_swaps_preserve_all_states(self, tmp_path: Path) -> None:
        original = tmp_path / "episode.mkv"
        original.write_bytes(b"state A")
        for index, content in ((1, b"state B"), (2, b"state C"), (3, b"state D")):
            remuxed = tmp_path / f"r{index}.mkv"
            remuxed.write_bytes(content)
            StreamCleaner._swap(original, remuxed)

        assert original.read_bytes() == b"state D"
        contents = {path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
        # every historical state survives: A, B, C plus the current D
        assert contents == {b"state A", b"state B", b"state C", b"state D"}

    def test_full_generation_cap_refuses_instead_of_deleting(self, tmp_path: Path) -> None:
        """When all backup generations are occupied, a further cleanup refuses
        with a clear error instead of silently destroying the oldest backup —
        and the refused swap changes nothing on disk."""
        original = tmp_path / "episode.mkv"
        original.write_bytes(b"state A")
        for index in range(1, 7):  # fills .bak plus generations .bak.1..5
            remuxed = tmp_path / f"r{index}.mkv"
            remuxed.write_bytes(f"state {index}".encode())
            StreamCleaner._swap(original, remuxed)

        remuxed7 = tmp_path / "r7.mkv"
        remuxed7.write_bytes(b"state 7")
        before = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
        with pytest.raises(StreamCleanError, match="backup"):
            StreamCleaner._swap(original, remuxed7)
        after = {path.name: path.read_bytes() for path in tmp_path.iterdir() if path.is_file()}
        assert after == before
        assert original.read_bytes() == b"state 6"
        assert b"state A" in set(after.values())


class TestCleanupTargetSafety:
    """Audit 3.2: the remux target must be an exclusively reserved temp path —
    a pre-existing <stem>.clean.mkv (user file or earlier run) is never used or
    deleted, and failures leave no cleaner-owned output behind."""

    def test_existing_clean_mkv_is_never_used_as_target(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        original = tmp_path / "episode.mkv"
        original.write_bytes(b"ORIGINAL DATA")
        stale = tmp_path / "episode.mkv.clean.mkv"
        stale.write_bytes(b"USER FILE DO NOT TOUCH")

        fake = _FakeMkvmerge(tmp_path)
        monkeypatch.setattr(stream_cleaner_module.subprocess, "run", fake)
        monkeypatch.setattr(StreamCleaner, "_duration_of", lambda self, path: 100.0)

        cleaner = StreamCleaner(tmp_path / "mkvmerge.exe")
        cleaner.apply(_cleanup_plan(original))

        assert stale.read_bytes() == b"USER FILE DO NOT TOUCH"
        assert original.read_bytes() == b"REMUXED"
        out_targets = [cmd[cmd.index("-o") + 1] for cmd in fake.commands if "-o" in cmd]
        assert out_targets
        assert all(Path(target).name != stale.name for target in out_targets)
        assert all(Path(target).name.endswith(".tmp.mkv") for target in out_targets)

    def test_failed_remux_leaves_no_cleaner_output(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        original = tmp_path / "episode.mkv"
        original.write_bytes(b"ORIGINAL DATA")
        fake = _FakeMkvmerge(tmp_path, exit_code=2)
        monkeypatch.setattr(stream_cleaner_module.subprocess, "run", fake)
        monkeypatch.setattr(StreamCleaner, "_duration_of", lambda self, path: 100.0)

        cleaner = StreamCleaner(tmp_path / "mkvmerge.exe")
        with pytest.raises(StreamCleanError):
            cleaner.apply(_cleanup_plan(original))

        leftovers = [path.name for path in tmp_path.iterdir() if path.name.endswith(".tmp.mkv")]
        assert leftovers == [], "cleaner-owned temp output must be cleaned up on failure"
        assert original.read_bytes() == b"ORIGINAL DATA"

    def test_existing_caller_destination_is_refused(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """An explicitly requested destination that already exists (caller
        file) is refused before mkvmerge runs — never overwritten or deleted."""
        original = tmp_path / "episode.mkv"
        original.write_bytes(b"ORIGINAL DATA")
        caller_target = tmp_path / "user-target.mkv"
        caller_target.write_bytes(b"CALLER FILE")

        fake = _FakeMkvmerge(tmp_path)
        monkeypatch.setattr(stream_cleaner_module.subprocess, "run", fake)
        monkeypatch.setattr(StreamCleaner, "_duration_of", lambda self, path: 100.0)

        cleaner = StreamCleaner(tmp_path / "mkvmerge.exe")
        plan = _cleanup_plan(original)
        plan.destination = caller_target
        with pytest.raises(StreamCleanError, match="already exists"):
            cleaner.apply(plan)
        assert caller_target.read_bytes() == b"CALLER FILE"
        assert original.read_bytes() == b"ORIGINAL DATA"


class TestForcedOnlyNoSubtitles:
    """Audit 3.3: forced-only cleanup with NO forced track must actually drop
    all subtitle tracks — omitting --subtitle-tracks silently keeps mkvmerge's
    default selection instead of the plan shown to the user."""

    def test_empty_keep_list_passes_no_subtitles(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        original = tmp_path / "episode.mkv"
        original.write_bytes(b"ORIGINAL DATA")
        fake = _FakeMkvmerge(tmp_path)
        monkeypatch.setattr(stream_cleaner_module.subprocess, "run", fake)
        monkeypatch.setattr(StreamCleaner, "_duration_of", lambda self, path: 100.0)

        cleaner = StreamCleaner(tmp_path / "mkvmerge.exe")
        cleaner.apply(_cleanup_plan(original, forced_only_no_match=True))

        command = fake.commands[-1]
        assert "--no-subtitles" in command
        assert "--subtitle-tracks" not in command

    def test_non_empty_keep_list_uses_tracks_flag(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        original = tmp_path / "episode.mkv"
        original.write_bytes(b"ORIGINAL DATA")
        fake = _FakeMkvmerge(tmp_path)
        monkeypatch.setattr(stream_cleaner_module.subprocess, "run", fake)
        monkeypatch.setattr(StreamCleaner, "_duration_of", lambda self, path: 100.0)

        cleaner = StreamCleaner(tmp_path / "mkvmerge.exe")
        cleaner.apply(_cleanup_plan(original))

        command = fake.commands[-1]
        assert "--no-subtitles" not in command
        assert "--subtitle-tracks" in command
