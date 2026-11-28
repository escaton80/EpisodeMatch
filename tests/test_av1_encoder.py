"""Tests for Av1EncoderQueue.add_job overwrite guard (audit B3)."""

from __future__ import annotations

from pathlib import Path

import pytest

from episodematch.core.exceptions import EncodingError
from episodematch.postprocess.av1_encoder import Av1EncoderQueue, JobStatus


class TestAddJobOverwriteGuard:
    def _encoder(self, tmp_path: Path) -> Av1EncoderQueue:
        return Av1EncoderQueue(
            tmp_path / "ffmpeg.exe",
            state_path=tmp_path / "queue.json",
        )

    def test_add_job_refuses_existing_destination(self, tmp_path: Path) -> None:
        source = tmp_path / "title_t00.mkv"
        source.write_bytes(b"x")
        existing = tmp_path / "title_t00.av1.mkv"
        existing.write_bytes(b"previous encode")
        encoder = self._encoder(tmp_path)

        with pytest.raises(EncodingError, match="already exists"):
            encoder.add_job(source, existing)
        assert encoder.jobs == []  # nothing queued

    def test_add_job_overwrite_flag_allows_existing_destination(self, tmp_path: Path) -> None:
        source = tmp_path / "title_t00.mkv"
        source.write_bytes(b"x")
        existing = tmp_path / "title_t00.av1.mkv"
        existing.write_bytes(b"previous encode")
        encoder = self._encoder(tmp_path)

        job = encoder.add_job(source, existing, overwrite=True)
        assert job.destination == existing

    def test_add_job_ok_when_destination_missing(self, tmp_path: Path) -> None:
        source = tmp_path / "title_t00.mkv"
        source.write_bytes(b"x")
        encoder = self._encoder(tmp_path)

        job = encoder.add_job(source)
        assert job.destination == tmp_path / "title_t00.av1.mkv"
        assert not job.destination.exists()

class TestStderrDrain:
    """Audit D1: ffmpeg blocks on a full stderr pipe while the encoder only
    drains stdout — the job must drain stderr concurrently, not after wait()."""

    def test_flooded_stderr_does_not_deadlock(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import io
        import threading

        import episodematch.postprocess.av1_encoder as av1_module

        source = tmp_path / "title_t00.mkv"
        source.write_bytes(b"x")
        events: list[str] = []

        class FakeStderr:
            def __init__(self, eof: threading.Event) -> None:
                self._eof = eof
                self.data = "E " * 40000  # ~80 KB, enough to fill a real pipe

            def read(self, *args: object) -> str:
                events.append("stderr_read")
                self._eof.set()
                return self.data

        class FakeProcess:
            def __init__(self, tmp: Path) -> None:
                self._tmp = tmp
                self._stderr_eof = threading.Event()
                self.stdout = io.StringIO("out_time_us=1000000\n" * 50)
                self.stderr = FakeStderr(self._stderr_eof)
                self.returncode = 0

            def wait(self, timeout=None) -> int:
                # Emulates ffmpeg blocking on a full stderr buffer: wait()
                # cannot complete until the stderr pipe is consumed.
                events.append("wait_entered")
                self._stderr_eof.wait(timeout=10)
                # Emulate ffmpeg having written the encoded output (temp name
                # follows destination.stem + ".encoding" + suffix).
                (self._tmp / "title_t00.av1.encoding.mkv").write_bytes(b"encoded")
                events.append("wait_returned")
                return 0

            def kill(self) -> None: ...

            def terminate(self) -> None: ...

        fake_process = FakeProcess(tmp_path)
        monkeypatch.setattr(
            av1_module.subprocess, "Popen", lambda *args, **kwargs: fake_process
        )
        encoder = Av1EncoderQueue(tmp_path / "ffmpeg.exe", state_path=tmp_path / "queue.json")
        job = encoder.add_job(source)

        encoder.run()

        assert job.status == JobStatus.DONE
        # stderr must be drained while/concurrently-with wait(), not only after
        # wait() returned (that ordering deadlocks a real pipe).
        assert events.index("stderr_read") < events.index("wait_returned")


# ---------------------------------------------------------------------------
# Audit v0.12.1 batch 3 — no-clobber commit + interrupted-job requeue
# ---------------------------------------------------------------------------

import io  # noqa: E402

import episodematch.postprocess.av1_encoder as av1_module  # noqa: E402


def _fake_ffmpeg_process(tmp_path: Path):
    """FakeProcess in the TestStderrDrain style: writes the encoded temp output
    and exits 0 — enough for the DONE path (temp_target.replace(destination))."""

    class FakeStderr:
        data = ""

        def read(self, *args: object) -> str:
            return self.data

    class FakeProcess:
        def __init__(self) -> None:
            self.stdout = io.StringIO("out_time_us=1000000\n" * 10)
            self.stderr = FakeStderr()
            self.returncode = 0

        def wait(self, timeout=None) -> int:
            (tmp_path / "title_t00.av1.encoding.mkv").write_bytes(b"encoded")
            return 0

        def kill(self) -> None: ...

        def terminate(self) -> None: ...

    return FakeProcess()


class TestAv1NoClobber:
    """Audit 3.4: a destination that appears AFTER queueing (external process,
    later-created file, app pause) must never be replaced by the final commit —
    the job fails instead, unless the job was queued with overwrite=True."""

    def test_destination_created_after_queueing_is_not_replaced(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = tmp_path / "title_t00.mkv"
        source.write_bytes(b"x")
        encoder = Av1EncoderQueue(tmp_path / "ffmpeg.exe", state_path=tmp_path / "queue.json")
        job = encoder.add_job(source)

        destination = tmp_path / "title_t00.av1.mkv"
        destination.write_bytes(b"APPEARED LATER")

        popen_calls: list[int] = []

        def no_popen(*args: object, **kwargs: object) -> None:
            popen_calls.append(1)
            raise AssertionError("must not encode over an existing destination")

        monkeypatch.setattr(av1_module.subprocess, "Popen", no_popen)
        encoder.run()

        assert job.status == JobStatus.FAILED
        assert "exists" in (job.error or "")
        assert destination.read_bytes() == b"APPEARED LATER"
        assert popen_calls == []

    def test_overwrite_job_replaces_existing_destination(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = tmp_path / "title_t00.mkv"
        source.write_bytes(b"x")
        existing = tmp_path / "title_t00.av1.mkv"
        existing.write_bytes(b"old encode")
        encoder = Av1EncoderQueue(tmp_path / "ffmpeg.exe", state_path=tmp_path / "queue.json")
        job = encoder.add_job(source, existing, overwrite=True)
        assert job.overwrite is True  # the flag persists with the job

        monkeypatch.setattr(av1_module.subprocess, "Popen", lambda *a, **k: _fake_ffmpeg_process(tmp_path))
        encoder.run()

        assert job.status == JobStatus.DONE
        assert existing.read_bytes() == b"encoded"


class TestAv1Resume:
    """Audit 3.5: a persisted RUNNING job is a leftover from a previous
    process — requeue it on load instead of leaving it stuck forever."""

    def test_persisted_running_job_is_requeued_on_restart(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        source = tmp_path / "title_t00.mkv"
        source.write_bytes(b"x")
        state_path = tmp_path / "queue.json"

        encoder1 = Av1EncoderQueue(tmp_path / "ffmpeg.exe", state_path=state_path)
        job1 = encoder1.add_job(source)
        job1.status = JobStatus.RUNNING  # simulate a crash mid-encode
        encoder1._save_state()

        encoder2 = Av1EncoderQueue(tmp_path / "ffmpeg.exe", state_path=state_path)
        assert encoder2.jobs[0].status == JobStatus.PENDING
        assert encoder2.pending_jobs(), "the requeued job must be runnable"

        monkeypatch.setattr(av1_module.subprocess, "Popen", lambda *a, **k: _fake_ffmpeg_process(tmp_path))
        encoder2.run()
        assert encoder2.jobs[0].status == JobStatus.DONE
