"""Small local, versioned call records with no writes before both gates pass."""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .evidence import grounded_findings, objective_coverage
from .stt_config import stt_identity


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class Turn:
    turn_id: str
    question_id: str | None
    speaker: str
    text: str
    language: str
    start_ms: int
    end_ms: int
    interrupted: bool = False
    delivery: str = "unknown"
    corrects_turn_id: str | None = None


@dataclass
class CallRecord:
    output_dir: Path
    call_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    study_version: str = "v1"
    started_at: str = field(default_factory=utc_now)
    ended_at: str | None = None
    turns: list[Turn] = field(default_factory=list)
    findings: list[dict[str, Any]] = field(default_factory=list)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    usage: list[dict[str, Any]] = field(default_factory=list)
    extraction_status: str = "pending"
    clock_origin: float = field(default_factory=time.monotonic, repr=False)

    def offset_ms(self, monotonic_time: float | None = None) -> int:
        at = time.monotonic() if monotonic_time is None else monotonic_time
        return max(0, int((at - self.clock_origin) * 1000))

    def add_turn(
        self,
        question_id: str | None,
        speaker: str,
        text: str,
        language: str = "unknown",
        *,
        start_monotonic: float | None = None,
        end_monotonic: float | None = None,
    ) -> Turn:
        now = time.monotonic()
        start_at = now if start_monotonic is None else start_monotonic
        end_at = now if end_monotonic is None else end_monotonic
        start_ms = self.offset_ms(start_at)
        end_ms = max(start_ms, self.offset_ms(end_at))
        turn = Turn(
            turn_id=str(uuid.uuid4()),
            question_id=question_id,
            speaker=speaker,
            text=text,
            language=language,
            start_ms=start_ms,
            end_ms=end_ms,
        )
        self.turns.append(turn)
        return turn

    def checkpoint(self) -> Path | None:
        if not self.turns:
            return None
        self._ensure_private_directory(self.output_dir)
        destination = self.output_dir / f"{self.call_id}.json"
        turns = [asdict(turn) for turn in self.turns]
        payload = {
            "schema_version": 1,
            "call_id": self.call_id,
            "outcome": "incomplete",
            "study_version": self.study_version,
            "started_at": self.started_at,
            "ended_at": None,
            "consent": True,
            "adult_confirmed": True,
            "models": {
                "stt": stt_identity()[1],
                "stt_provider": stt_identity()[0],
                "llm": os.getenv("OPENAI_MODEL", "gpt-6-luna"),
                "tts": os.getenv("ELEVENLABS_MODEL", "eleven_v4_turbo"),
            },
            "turns": turns,
            "findings": grounded_findings(self.findings, turns),
            "metrics": self.metrics,
            "usage": self.usage,
            "extraction_status": self.extraction_status,
        }
        self._atomic_json(destination, payload)
        return destination

    def finish(
        self,
        outcome: str,
        *,
        consent: bool,
        adult_confirmed: bool,
        skipped_question_ids: tuple[str, ...] = (),
    ) -> Path | None:
        self.ended_at = utc_now()
        if outcome in {"declined", "ineligible", "unconfirmed", "withdrawn"} or not (
            consent and adult_confirmed
        ):
            # Eligibility and refusal calls intentionally retain no transcript.
            destination = self.output_dir / f"{self.call_id}.json"
            self.turns.clear()
            self.findings.clear()
            self.metrics.clear()
            self.extraction_status = "pending"
            self._ensure_private_directory(self.output_dir)
            destination.unlink(missing_ok=True)
            for temporary in self.output_dir.glob(f".{destination.name}.*.tmp"):
                temporary.unlink(missing_ok=True)
            payload = {
                "schema_version": 1,
                "call_id": self.call_id,
                "outcome": outcome,
                "objectives": objective_coverage([]),
            }
            if self.usage:
                payload["usage"] = self.usage
            self._atomic_json(destination, payload)
            return destination
        self.findings = grounded_findings(self.findings, [asdict(turn) for turn in self.turns])
        payload = {
            "schema_version": 1,
            "call_id": self.call_id,
            "outcome": outcome,
            "study_version": self.study_version,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "consent": True,
            "adult_confirmed": True,
            "models": {
                "stt": stt_identity()[1],
                "stt_provider": stt_identity()[0],
                "llm": os.getenv("OPENAI_MODEL", "gpt-6-luna"),
                "tts": os.getenv("ELEVENLABS_MODEL", "eleven_v4_turbo"),
            },
            "turns": [asdict(turn) for turn in self.turns],
            "findings": self.findings,
            "objectives": objective_coverage(self.findings, skipped_question_ids),
            "metrics": self.metrics,
            "usage": self.usage,
            "extraction_status": self.extraction_status,
        }
        self._ensure_private_directory(self.output_dir)
        destination = self.output_dir / f"{self.call_id}.json"
        if skipped_question_ids:
            payload["skipped_question_ids"] = list(skipped_question_ids)
        self._atomic_json(destination, payload)
        return destination

    @staticmethod
    def _ensure_private_directory(directory: Path) -> None:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.chmod(0o700)

    @staticmethod
    def _atomic_json(destination: Path, payload: dict[str, Any]) -> None:
        CallRecord._ensure_private_directory(destination.parent)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temp_path = Path(temporary.name)
            os.fchmod(temporary.fileno(), 0o600)
            temporary.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temp_path, destination)
