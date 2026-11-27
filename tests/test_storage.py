import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gesture_recognition.storage import GestureStore


class GestureStoreTests(unittest.TestCase):
    def test_save_and_reload_recording(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gestures.json"
            store = GestureStore(path, model_id="test/model", sequence_length=4)
            count = store.save("starta", [np.asarray([1.0, 0.0])] * 3)

            self.assertEqual(count, 1)
            self.assertEqual(store.summary(), {"starta": 1})
            saved = store.templates()["starta"][0]
            self.assertEqual(len(saved), 4)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["model_id"], "test/model")

    def test_model_mismatch_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gestures.json"
            path.write_text(
                json.dumps({"model_id": "old/model", "gestures": {}}),
                encoding="utf-8",
            )
            store = GestureStore(path, model_id="new/model")

            with self.assertRaisesRegex(ValueError, "different model"):
                store.templates()

    def test_empty_name_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = GestureStore(Path(directory) / "gestures.json", model_id="test/model")

            with self.assertRaisesRegex(ValueError, "Enter a name"):
                store.save(" ", [np.asarray([1.0, 0.0])])


if __name__ == "__main__":
    unittest.main()
