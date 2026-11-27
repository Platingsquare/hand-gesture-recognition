import unittest

import numpy as np

from gesture_recognition.matcher import dtw_distance, recognize, resample_sequence


class MatcherTests(unittest.TestCase):
    def test_identical_sequences_have_zero_distance(self) -> None:
        sequence = [[1.0, 0.0], [0.0, 1.0]]
        self.assertAlmostEqual(dtw_distance(sequence, sequence), 0.0)

    def test_dtw_handles_different_playback_lengths(self) -> None:
        template = [[1.0, 0.0], [0.0, 1.0]]
        played = [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
        self.assertAlmostEqual(dtw_distance(template, played), 0.0)

    def test_unknown_gesture_is_rejected_by_threshold(self) -> None:
        templates = {"vinka": [[[1.0, 0.0], [0.0, 1.0]]]}
        label, distance = recognize([[0.0, 1.0], [1.0, 0.0]], templates, 0.1)
        self.assertIsNone(label)
        self.assertIsNotNone(distance)

    def test_recognizes_closest_personal_template(self) -> None:
        templates = {
            "vinka": [[[1.0, 0.0], [0.0, 1.0]]],
            "knytnäve": [[[0.0, 1.0], [-1.0, 0.0]]],
        }
        label, _ = recognize([[1.0, 0.0], [0.0, 1.0]], templates, 0.2)
        self.assertEqual(label, "vinka")

    def test_resample_returns_requested_frame_count(self) -> None:
        result = resample_sequence(
            [np.asarray([1.0, 0.0]), np.asarray([0.0, 1.0])],
            length=5,
        )
        self.assertEqual(len(result), 5)
        self.assertEqual(len(result[0]), 2)


if __name__ == "__main__":
    unittest.main()
