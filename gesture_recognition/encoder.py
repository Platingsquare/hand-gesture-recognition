from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image


class HuggingFaceImageEncoder:
    """Lazily load a Hugging Face vision model and encode RGB frames."""

    def __init__(self, model_id: str) -> None:
        self.model_id = model_id
        self._processor: Any = None
        self._model: Any = None
        self._torch: Any = None
        self._device: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return

        import torch
        from transformers import AutoImageProcessor, AutoModel

        self._torch = torch
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(self._device)
        self._model.eval()

    def encode(self, frame: np.ndarray) -> np.ndarray:
        self._load()
        image = Image.fromarray(np.asarray(frame, dtype=np.uint8)).convert("RGB")
        inputs = self._processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self._device) for key, value in inputs.items()}

        with self._torch.inference_mode():
            outputs = self._model(**inputs)
            if getattr(outputs, "pooler_output", None) is not None:
                embedding = outputs.pooler_output
            elif getattr(outputs, "last_hidden_state", None) is not None:
                embedding = outputs.last_hidden_state[:, 0]
            else:
                raise ValueError(
                    f"Hugging Face model '{self.model_id}' does not expose "
                    "pooler_output or last_hidden_state."
                )
            embedding = self._torch.nn.functional.normalize(embedding, dim=-1)

        return embedding[0].detach().cpu().numpy().astype(np.float32)
