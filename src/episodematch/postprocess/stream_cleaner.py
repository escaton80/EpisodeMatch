"""Optional track cleanup: forced-subtitle detection and audio/subtitle pruning.

Safety model:

1. analyse the probed streams and build a keep-list,
2. remux to a temp file with ``mkvmerge`` (never in place),
3. verify the temp file's duration matches the source within ±1 s,
4. atomically swap it in (the original is kept as ``.bak`` until success).

"Forced" subtitle tracks are detected by the disposition flag *or* by event
coverage below the configured threshold (default 15% of the runtime) — pure
signs/songs tracks get flagged so they can be dropped with the "forced only"
policy.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from episodematch.core.exceptions import StreamCleanError
from episodematch.core.models import MkvFile, StreamInfo, SubtitleFormat, StreamType

logger = logging.getLogger(__name__)

_TIMEOUT = 1800  # remuxing can take a while on big files


@dataclass
class SubtitleTrackAnalysis:
    """Coverage analysis of one subtitle track."""

    stream: StreamInfo
    is_forced_flag: bool
    event_count: int
    coverage: float  # seconds with active subtitles / duration
    coverage_ratio: float  # coverage / duration (0..1)

    @property
    def looks_forced(self) -> bool:
        return self.is_forced_flag or (0.0 < self.coverage_ratio <= 0.15)


@dataclass
class CleanupPlan:
    """Keep/remove decision for one file."""

    file_path: Path
    keep_audio_indices: list[int] = field(default_factory=list)
    keep_subtitle_indices: list[int] = field(default_factory=list)
    remove_audio: list[StreamInfo] = field(default_factory=list)
    remove_subtitles: list[StreamInfo] = field(default_factory=list)
    forced_subtitles: list[SubtitleTrackAnalysis] = field(default_factory=list)
    destination: Path | None = None

    @property
    def is_noop(self) -> bool:
        return not self.remove_audio and not self.remove_subtitles

    def summary(self) -> str:
        if self.is_noop:
            return f"{self.file_path.name}: nothing to remove"
        return (
            f"{self.file_path.name}: remove {len(self.remove_audio)} audio / "
            f"{len(self.remove_subtitles)} subtitle tracks"
        )


def analyze_subtitle_streams(
    mkv: MkvFile,
    *,
    durations: dict[int, float] | None = None,
) -> list[SubtitleTrackAnalysis]:
    """Analyse subtitle tracks; ``durations`` maps stream index -> covered seconds.

    When coverage data is unavailable (no extraction), only the disposition flag
    is used. Extraction-based coverage comes from transcripts (sum of line
    durations per track); the 15% threshold is applied by
    :attr:`SubtitleTrackAnalysis.looks_forced`.
    """
    durations = durations or {}
    duration = mkv.duration_seconds or 0.0
    analyses: list[SubtitleTrackAnalysis] = []
    for stream in mkv.subtitle_streams:
        covered = durations.get(stream.index, 0.0)
        ratio = (covered / duration) if duration > 0 else 0.0
        analyses.append(
            SubtitleTrackAnalysis(
                stream=stream,
                is_forced_flag=stream.forced,
                event_count=0,
                coverage=covered,
                coverage_ratio=ratio,
            )
        )
    return analyses


def build_cleanup_plan(
    mkv: MkvFile,
    *,
    preferred_languages: list[str],
    keep_commentary: bool = False,
    forced_only_subtitles: bool = False,
    subtitle_analyses: list[SubtitleTrackAnalysis] | None = None,
) -> CleanupPlan:
    """Decide which tracks to keep.

    Policy:

    * audio: keep tracks in ``preferred_languages`` (or all if none match),
      optionally keep commentary tracks,
    * subtitles: with ``forced_only_subtitles`` keep only tracks that look forced;
      otherwise keep all.
    """
    plan = CleanupPlan(file_path=mkv.path)
    preferred = [code.lower() for code in preferred_languages]

    audio_streams = mkv.audio_streams
    matching = [s for s in audio_streams if (s.language or "").lower() in preferred]
    keep_audio = matching if matching else audio_streams
    if not keep_commentary:
        keep_audio = [s for s in keep_audio if not s.commentary] or keep_audio
    for stream in audio_streams:
        if stream not in keep_audio:
            plan.remove_audio.append(stream)
    plan.keep_audio_indices = [s.index for s in keep_audio]

    analyses = {analysis.stream.index: analysis for analysis in (subtitle_analyses or [])}
    keep_subtitles: list[StreamInfo] = []
    for stream in mkv.subtitle_streams:
        analysis = analyses.get(stream.index)
        if forced_only_subtitles:
            looks_forced = analysis.looks_forced if analysis else stream.forced
            if looks_forced:
                keep_subtitles.append(stream)
            else:
                plan.remove_subtitles.append(stream)
        else:
            keep_subtitles.append(stream)
    plan.keep_subtitle_indices = [s.index for s in keep_subtitles]
    plan.forced_subtitles = [a for a in (subtitle_analyses or []) if a.looks_forced]
    return plan


class StreamCleaner:
    """Applies cleanup plans via a safe mkvmerge remux."""

    #: Number of rotated backup generations (.bak.1 .. .bak.N) kept next to
    #: the .bak. Audit 3.1: older backups are NEVER deleted — when all
    #: generations are occupied, further cleanups refuse instead of losing
    #: history (the old `.bak.old` rotation destroyed the original
    #: pre-cleanup state on the third swap).
    _MAX_BACKUP_GENERATIONS = 5

    def __init__(self, mkvmerge_path: Path) -> None:
        self._mkvmerge = Path(mkvmerge_path)

    def apply(self, plan: CleanupPlan, *, dry_run: bool = False) -> Path:
        """Remux the file without the removed tracks; returns the new file path."""
        if plan.is_noop:
            return plan.file_path
        caller_destination = plan.destination
        if caller_destination is not None:
            if caller_destination.exists():
                raise StreamCleanError(f"Cleanup target already exists: {caller_destination}")
            temp_target = caller_destination
        else:
            # Audit v0.12.1 batch 3 (3.2): exclusively reserved temp target —
            # a pre-existing <stem>.clean.mkv (user file or a leftover from an
            # earlier failed run) is never used as the mkvmerge output nor
            # deleted afterwards.
            temp_target = plan.file_path.with_name(
                f"{plan.file_path.stem}.clean-{uuid4().hex[:8]}.tmp.mkv"
            )
        command = [str(self._mkvmerge), "--quiet", "-o", str(temp_target)]
        audio_keep = ",".join(str(index) for index in plan.keep_audio_indices)
        subtitle_keep = ",".join(str(index) for index in plan.keep_subtitle_indices)
        if audio_keep:
            command += ["--audio-tracks", audio_keep]
        elif plan.remove_audio:
            command += ["--no-audio"]
        if subtitle_keep:
            command += ["--subtitle-tracks", subtitle_keep]
        elif plan.remove_subtitles:
            # Audit v0.12.1 batch 3 (3.3): the keep-list is empty but the plan
            # marks subtitle tracks for removal — omitting the flag would
            # silently keep mkvmerge's default selection instead of the plan
            # shown to the user.
            command += ["--no-subtitles"]
        command.append(str(plan.file_path))
        if dry_run:
            logger.info("Dry run cleanup: %s", " ".join(command))
            return caller_destination or plan.file_path.with_name(f"{plan.file_path.stem}.clean.mkv")
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=_TIMEOUT,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            raise StreamCleanError(f"Cannot execute mkvmerge: {exc}") from exc
        if completed.returncode not in (0, 1):  # 1 = warnings, still produced output
            if caller_destination is None:
                temp_target.unlink(missing_ok=True)  # cleaner-owned: clean up
            raise StreamCleanError(
                f"mkvmerge remux failed (exit {completed.returncode}): {(completed.stderr or '')[:300]}"
            )
        if not temp_target.is_file():
            raise StreamCleanError(f"mkvmerge produced no output at {temp_target}")
        try:
            self._verify_duration(plan.file_path, temp_target)
        except StreamCleanError:
            if caller_destination is None:
                temp_target.unlink(missing_ok=True)  # cleaner-owned: clean up
            raise
        self._swap(plan.file_path, temp_target)
        return plan.file_path

    def _verify_duration(self, source: Path, destination: Path, *, tolerance: float = 1.0) -> None:
        """Compare durations via mkvmerge -J; refuse to swap on mismatch.

        Audit 3.2: this method never deletes anything — the caller decides
        whether the target is cleaner-owned (temp path, removed on failure) or
        caller-owned (explicit destination, never touched).
        """
        source_duration = self._duration_of(source)
        destination_duration = self._duration_of(destination)
        if source_duration is None or destination_duration is None:
            logger.warning("Duration verification skipped (mkvmerge -J unavailable)")
            return
        if abs(source_duration - destination_duration) > tolerance:
            raise StreamCleanError(
                f"Remux verification failed: duration changed from {source_duration:.2f}s "
                f"to {destination_duration:.2f}s (>{tolerance:.1f}s tolerance)"
            )
        logger.debug("Duration verification OK (%.2fs)", destination_duration)

    def _duration_of(self, path: Path) -> float | None:
        command = [str(self._mkvmerge), "-J", str(path)]
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
                timeout=120,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if not completed.stdout:
            return None
        import json

        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError:
            return None
        properties = (payload.get("container") or {}).get("properties") or {}
        duration_ns = properties.get("duration")
        return duration_ns / 1_000_000_000.0 if isinstance(duration_ns, (int, float)) else None

    @staticmethod
    def _swap(original: Path, remuxed: Path) -> None:
        """Replace the original with the remuxed file, keeping backups.

        Audit v0.12.1 batch 3 (3.1): backups rotate through numbered
        generations (``.bak.1`` = state before the previous swap, higher
        numbers = older) and are NEVER deleted — the previous `.bak.old`
        rotation destroyed the original pre-cleanup state on the third swap.
        When all generations are occupied, further swaps refuse with a clear
        error instead of silently losing history.
        """
        backup = original.with_name(original.name + ".bak")
        if backup.exists():
            highest = 0
            for generation in range(1, StreamCleaner._MAX_BACKUP_GENERATIONS + 1):
                if original.with_name(f"{original.name}.bak.{generation}").exists():
                    highest = generation
            if highest >= StreamCleaner._MAX_BACKUP_GENERATIONS:
                raise StreamCleanError(
                    f"All backup generations are occupied ({original.name}.bak .. "
                    f".bak.{StreamCleaner._MAX_BACKUP_GENERATIONS}) — remove old "
                    "backups before cleaning this file again."
                )
            # shift the generation chain up (highest first, so each target is free)
            for generation in range(highest, 0, -1):
                source_gen = original.with_name(f"{original.name}.bak.{generation}")
                source_gen.rename(original.with_name(f"{original.name}.bak.{generation + 1}"))
            backup.rename(original.with_name(f"{original.name}.bak.1"))
        original.rename(backup)
        try:
            remuxed.rename(original)
        except OSError:
            backup.rename(original)  # roll back
            raise
        logger.info("Cleanup applied (%s kept as .bak)", backup.name)
