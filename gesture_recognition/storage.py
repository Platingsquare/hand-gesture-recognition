from __future__ import annotations

import json
import os
import tempfile
import threading
from pathlib import Path
from typing import Sequence

import numpy as np

from gesture_recognition.matcher import resample_sequence


class GestureStore:
    def __init__(self, path: Path, model_id: str, sequence_length: int = 24) -> None:
        self.path = path
        self.model_id = model_id
        self.sequence_length = sequence_length
        self._lock = threading.Lock()

    def _read(self) -> dict[str, list[list[list[float]]]]:
        if not self.path.exists():
            return {}

        with self.path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid gesture database format in '{self.path}'.")
        if data.get("model_id") != self.model_id:
            raise ValueError(
                f"Stored gestures in '{self.path}' use a different model. "
                "Choose the matching model or remove this model's recordings."
            )
        gestures = data.get("gestures")
        if not isinstance(gestures, dict):
            raise ValueError(f"Invalid gesture database format in '{self.path}'.")
        return gestures

    def templates(self) -> dict[str, list[list[list[float]]]]:
        with self._lock:
            return self._read()

    def save(self, label: str, frames: Sequence[np.ndarray]) -> int:
        label = label.strip()
        if not label:
            raise ValueError("Enter a name for the gesture before saving.")
        if len(label) > 40:
            raise ValueError("Gesture names must be 40 characters or fewer.")

        recording = resample_sequence(frames, self.sequence_length)
        with self._lock:
            gestures = self._read()
            gestures.setdefault(label, []).append(recording)
            data = {"model_id": self.model_id, "gestures": gestures}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary_path: str | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.path.parent,
                    prefix=f".{self.path.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as file:
                    temporary_path = file.name
                    json.dump(data, file, ensure_ascii=False)
                    file.flush()
                    os.fsync(file.fileno())
                os.replace(temporary_path, self.path)
            finally:
                if temporary_path and os.path.exists(temporary_path):
                    os.unlink(temporary_path)
            return len(gestures[label])

    def summary(self) -> dict[str, int]:
        return {
            label: len(recordings)
            for label, recordings in self.templates().items()
        }
