"""Tests for the LLM arbiter verdict validation (audit v0.12.1 batch 2, 2.6).

The arbiter trusts model output far too much historically: a non-finite
confidence ("NaN") survived min/max clamping as 1.0 — a fully certain episode
assignment from malformed output. Non-finite values must be rejected outright.
"""

from __future__ import annotations

import pytest

from episodematch.core.models import Evidence, MatchCandidate, Pillar
from episodematch.matcher.llm_arbiter import LlmArbiter, LlmSettings, merge_verdict_into_candidates


def _arbiter() -> LlmArbiter:
    return LlmArbiter(LlmSettings(api_key="test-key"))


def _payload(*assignments: dict) -> dict:
    return {"assignments": list(assignments), "notes": ""}


class TestLlmVerdictValidation:
    def test_nan_confidence_is_rejected_not_promoted(self) -> None:
        verdict = _arbiter()._validate(
            _payload(
                {"file": "f.mkv", "episode": 1, "confidence": "NaN", "reason": "r1"},
                {"file": "g.mkv", "episode": 2, "confidence": 0.8, "reason": "r2"},
            ),
            "raw",
        )
        files = [assignment.file for assignment in verdict.assignments]
        assert files == ["g.mkv"], "the NaN assignment must be dropped entirely"
        assert verdict.assignments[0].confidence == 0.8

    def test_inf_confidence_is_rejected(self) -> None:
        verdict = _arbiter()._validate(
            _payload(
                {"file": "f.mkv", "episode": 1, "confidence": "inf", "reason": "r1"},
                {"file": "g.mkv", "episode": 2, "confidence": 0.5, "reason": "r2"},
            ),
            "raw",
        )
        assert [assignment.file for assignment in verdict.assignments] == ["g.mkv"]

    def test_float_nan_confidence_is_rejected(self) -> None:
        """A verdict where EVERY assignment carries a non-finite confidence is
        garbage → format error (the arbiter retry loop handles it)."""
        from episodematch.matcher.llm_arbiter import LlmResponseFormatError

        with pytest.raises(LlmResponseFormatError):
            _arbiter()._validate(
                _payload({"file": "f.mkv", "episode": 1, "confidence": float("nan"), "reason": "r1"}),
                "raw",
            )

    def test_valid_verdict_unchanged(self) -> None:
        verdict = _arbiter()._validate(
            _payload({"file": "f.mkv", "episode": 1, "confidence": 0.9, "reason": "ok"}),
            "raw",
        )
        assert len(verdict.assignments) == 1
        assert verdict.assignments[0].confidence == 0.9


class TestMergeRejectsNonFinite:
    def test_nan_verdict_contributes_no_evidence(self) -> None:
        """A NaN assignment mixed among valid ones is dropped BEFORE the merge,
        so it can never contribute an LLM evidence or episode score."""
        verdict = _arbiter()._validate(
            _payload(
                {"file": "f.mkv", "episode": 1, "confidence": "NaN", "reason": "r1"},
                {"file": "h.mkv", "episode": 3, "confidence": 0.6, "reason": "ok"},
            ),
            "raw",
        )
        candidate = MatchCandidate(file_path="D:/rips/f.mkv")
        candidate.add_evidence(Evidence(pillar=Pillar.VISUAL, kind="title", score=0.4, summary="t", episode_hint=2))
        merge_verdict_into_candidates(verdict, [candidate])
        assert not [e for e in candidate.evidence if e.pillar is Pillar.LLM]
        assert candidate.episode_scores.get(1, 0.0) == 0.0
