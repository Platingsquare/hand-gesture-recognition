from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from gesture_recognition.encoder import HuggingFaceImageEncoder
from gesture_recognition.matcher import recognize
from gesture_recognition.storage import GestureStore

ROOT = Path(__file__).resolve().parent.parent
MAX_RECORDING_FRAMES = 240
MIN_RECOGNITION_FRAMES = 8
SEQUENCE_LENGTH = 24


def load_config() -> dict[str, Any]:
    with (ROOT / "config.json").open("r", encoding="utf-8") as file:
        config = json.load(file)
    model_id = os.environ.get("HF_MODEL_ID", config.get("model_id"))
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Set a non-empty model_id in config.json or HF_MODEL_ID.")
    threshold = float(config.get("similarity_threshold", 0.35))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("similarity_threshold in config.json must be between 0 and 1.")
    return {"model_id": model_id.strip(), "similarity_threshold": threshold}


def create_app() -> gr.Blocks:
    config = load_config()
    model_id = config["model_id"]
    model_key = hashlib.sha256(model_id.encode("utf-8")).hexdigest()[:12]
    store = GestureStore(
        ROOT / "recordings" / f"{model_key}.json",
        model_id=model_id,
        sequence_length=SEQUENCE_LENGTH,
    )
    encoder = HuggingFaceImageEncoder(model_id)
    initial_templates = store.templates()

    def start_recording(label: str) -> tuple[bool, list[list[float]], str]:
        if not label or not label.strip():
            return False, [], "Skriv ett gestnamn innan du börjar spela in."
        return True, [], f"Spelar in «{label.strip()}». Gör gesten framför kameran."

    def process_frame(
        frame: np.ndarray | None,
        label: str,
        is_recording: bool,
        recorded_frames: list[list[float]],
        live_frames: list[list[float]],
        threshold: float,
    ) -> tuple[str, list[list[float]], list[list[float]], str]:
        if frame is None:
            return "Väntar på kamerabild…", recorded_frames, live_frames, "Kameran är inte aktiv."

        embedding = encoder.encode(frame)
        if is_recording:
            if len(recorded_frames) >= MAX_RECORDING_FRAMES:
                recording_status = "Inspelningen är full. Spara gesten eller börja om."
            else:
                recorded_frames = recorded_frames + [embedding.tolist()]
                recording_status = (
                    f"Spelar in «{label.strip()}»: {len(recorded_frames)} bildrutor."
                )
        else:
            recording_status = "Kameran är igång."

        live_frames = (live_frames + [embedding.tolist()])[-SEQUENCE_LENGTH:]
        if len(live_frames) < MIN_RECOGNITION_FRAMES:
            prediction = "Rör handen framför kameran för att börja känna igen gester."
        else:
            result, distance = recognize(
                live_frames,
                store.templates(),
                threshold=float(threshold),
            )
            if result is None and distance is None:
                prediction = "Spela in en egen gest för att komma igång."
            elif result is None:
                prediction = "Ingen känd gest"
            else:
                prediction = result

        return prediction, recorded_frames, live_frames, recording_status

    def save_recording(
        label: str,
        is_recording: bool,
        recorded_frames: list[list[float]],
    ) -> tuple[bool, list[list[float]], str, dict[str, int]]:
        if not is_recording:
            return False, [], "Tryck på «Börja spela in» först.", store.summary()
        try:
            count = store.save(
                label,
                [np.asarray(frame, dtype=np.float32) for frame in recorded_frames],
            )
        except ValueError as error:
            return True, recorded_frames, str(error), store.summary()
        status = f"Gesten «{label.strip()}» sparad. Du har {count} inspelning(ar) av den."
        return False, [], status, store.summary()

    with gr.Blocks(title="Egna handgester") as app:
        gr.Markdown(
            "# Egna handgester\n"
            "Kameran känner igen gester som du själv spelar in. "
            "Det här är **inte** en teckenspråksklassificerare."
        )
        prediction = gr.Textbox(
            label="Igenkänd gest",
            value="Starta kameran för att börja.",
            interactive=False,
        )
        with gr.Row():
            camera = gr.Image(
                label="Kamera",
                sources=["webcam"],
                type="numpy",
                streaming=True,
            )
            with gr.Column():
                gesture_name = gr.Textbox(
                    label="Namn på gest",
                    placeholder="t.ex. starta, stopp eller min gest",
                    max_length=40,
                )
                start_button = gr.Button("Börja spela in")
                save_button = gr.Button("Avsluta & spara gest", variant="primary")
                threshold = gr.Slider(
                    minimum=0.05,
                    maximum=1.0,
                    value=config["similarity_threshold"],
                    step=0.01,
                    label="Matchningskänslighet (lägre = striktare)",
                )
                status = gr.Textbox(
                    label="Status",
                    value="Tillåt kameran och börja spela in en gest.",
                    interactive=False,
                )
                recordings = gr.JSON(
                    label="Dina inspelade gester (antal exempel)",
                    value={label: len(items) for label, items in initial_templates.items()},
                )

        is_recording = gr.State(False)
        recorded_frames = gr.State([])
        live_frames = gr.State([])
        start_button.click(
            start_recording,
            inputs=[gesture_name],
            outputs=[is_recording, recorded_frames, status],
        )
        save_button.click(
            save_recording,
            inputs=[gesture_name, is_recording, recorded_frames],
            outputs=[is_recording, recorded_frames, status, recordings],
        )
        camera.stream(
            process_frame,
            inputs=[
                camera,
                gesture_name,
                is_recording,
                recorded_frames,
                live_frames,
                threshold,
            ],
            outputs=[prediction, recorded_frames, live_frames, status],
            stream_every=0.25,
            concurrency_limit=1,
        )

        gr.Markdown(
            f"Modell: `{model_id}`. Första bildrutan kan ta längre tid medan modellen hämtas."
        )

    return app
