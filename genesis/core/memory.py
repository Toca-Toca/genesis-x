"""Small, validated JSON experience store with nearest-context retrieval."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any
import uuid


def adaptive_model_key(challenge_name: str, feature_count: int,
                       model_identity: str) -> str:
    if not challenge_name or feature_count < 1 or not model_identity:
        raise ValueError("challenge name, positive feature count, and model identity are required")
    return f"{challenge_name}:feature-online-v1:{feature_count}:{model_identity}"


class AdaptiveModelMemory:
    """Persistent, task-keyed state for feature-based online learners."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.models: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid adaptive model memory {self.path}: {exc}") from exc
            if (not isinstance(payload, dict) or payload.get("version") != 1
                    or not isinstance(payload.get("models"), dict)):
                raise ValueError(f"Invalid adaptive model memory format: {self.path}")
            self.models = payload["models"]

    def load(self, task_key: str) -> dict[str, Any] | None:
        model = self.models.get(task_key)
        if model is None:
            return None
        if (not isinstance(model, dict)
                or not isinstance(model.get("feature_weights"), list)
                or not isinstance(model.get("feature_covariance"), list)
                or not isinstance(model.get("feature_updates"), int)):
            raise ValueError(f"Invalid model entry {task_key!r} in {self.path}")
        return {
            "feature_weights": model["feature_weights"],
            "feature_covariance": model["feature_covariance"],
            "feature_updates": model["feature_updates"],
            "pending_features": None,
            "signal_history": [],
        }

    def save(self, task_key: str, state: dict[str, Any]) -> None:
        weights = state.get("feature_weights")
        covariance = state.get("feature_covariance")
        updates = state.get("feature_updates")
        if (not isinstance(weights, list) or not isinstance(covariance, list)
                or not isinstance(updates, int) or updates < 1):
            raise ValueError("cannot persist an untrained or invalid adaptive model")
        self.models[task_key] = {
            "feature_weights": weights,
            "feature_covariance": covariance,
            "feature_updates": updates,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = self.path.with_name(
            f".{self.path.name}.{uuid.uuid4().hex}.tmp")
        try:
            temporary_path.write_text(
                json.dumps({"version": 1, "models": self.models},
                           indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary_path, self.path)
        finally:
            temporary_path.unlink(missing_ok=True)


class ExperienceMemory:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.records: list[dict[str, Any]] = []
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if not isinstance(raw, list):
                    raise ValueError("memory root must be a list")
                for record in raw:
                    self._validate(record)
                self.records = raw
            except (json.JSONDecodeError, ValueError, TypeError) as exc:
                raise ValueError(f"Invalid memory file {self.path}: {exc}") from exc

    @staticmethod
    def _validate(record: Any) -> None:
        if not isinstance(record, dict) or not isinstance(record.get("context"), list) or not isinstance(record.get("genome"), (int, float)) or not isinstance(record.get("reward"), (int, float)):
            raise ValueError("each memory record needs context, numeric genome, and numeric reward")
        if not record["context"] or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in record["context"]):
            raise ValueError("context must contain finite numbers")
        if not math.isfinite(record["genome"]) or not math.isfinite(record["reward"]):
            raise ValueError("genome and reward must be finite")

    def retrieve(self, context: list[float], *, max_distance: float = 0.20,
                 context_scales: list[float] | None = None,
                 strategy: str = "nearest") -> float | None:
        """Retrieve a genome within the context gate using nearest or best-reward policy."""
        if max_distance < 0:
            raise ValueError("max_distance must be non-negative")
        if strategy not in {"nearest", "best_reward"}:
            raise ValueError("strategy must be 'nearest' or 'best_reward'")
        if not context or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in context):
            raise ValueError("context must contain finite numbers")
        scales = context_scales or [1.0] * len(context)
        if len(scales) != len(context) or not all(math.isfinite(s) and s > 0 for s in scales):
            raise ValueError("context_scales must contain one positive finite value per context feature")
        candidates = [r for r in self.records if len(r["context"]) == len(context)]
        if not candidates:
            return None

        def distance(record: dict[str, Any]) -> float:
            squared = sum(((a - b) / scale) ** 2
                          for a, b, scale in zip(record["context"], context, scales))
            return math.sqrt(squared / len(context))

        eligible = [record for record in candidates if distance(record) <= max_distance]
        if not eligible:
            return None
        if strategy == "best_reward":
            best = max(eligible, key=lambda r: (r["reward"], -distance(r)))
        else:
            best = min(eligible, key=lambda r: (distance(r), -r["reward"]))
        return float(best["genome"])

    def add(self, context: list[float], genome: float, reward: float) -> None:
        record = {"context": list(context), "genome": float(genome), "reward": float(reward)}
        self._validate(record)
        self.records.append(record)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(self.path)
