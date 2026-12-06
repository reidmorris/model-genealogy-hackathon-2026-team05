import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from challenge.predict import SELFID_NAMES
from experiments.best_overall.teacher_signatures import (
    HERE,
    TEACHERS,
    TraceScores,
    adjust,
    build,
    grid,
    inkling_vote,
    matrix,
    stable_name,
)


class TeacherSignatureTests(unittest.TestCase):
    def test_agreeing_signals_count_once_and_disagreement_abstains(self):
        data = np.repeat([[0.0], [0.2], [0.4], [0.6]], 8, axis=1)
        changed = matrix(adjust(grid(data), {"beam": [1, 1], "inkling": [1, -1]}))
        beam = TEACHERS.index("beam")
        np.testing.assert_allclose(changed[:, beam], data[:, beam] * (4 / 2.8))
        np.testing.assert_array_equal(
            np.delete(changed, beam, 1), np.delete(data, beam, 1)
        )
        restored = matrix(adjust(grid(changed), {"beam": [-1]}))
        np.testing.assert_allclose(restored, data)

    def test_name_requires_one_teacher_on_both_prompt_halves(self):
        names = sorted(SELFID_NAMES)
        lift = np.zeros((len(names), 6))
        lift[names.index("Ergo"), :] = 2
        self.assertEqual(stable_name(lift), "ergo")
        lift[names.index("Beam"), 1::2] = 3
        self.assertIsNone(stable_name(lift))
        lift[names.index("Mistral"), :] = 5
        self.assertIsNone(stable_name(lift))

    def test_truncated_or_partial_suffix_abstains(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.npz"
            np.savez(
                path,
                uid=["probe"],
                off=[0, 2],
                ends=[3, 8],
                lp=[-9.0, -1.0],
            )
            scores = TraceScores(path)
            self.assertEqual(scores.span("probe", 3, 8), -0.2)
            self.assertIsNone(scores.span("probe", 4, 8))
            self.assertIsNone(scores.span("probe", 3, 10))
            self.assertIsNone(scores.span("absent", 3, 8))

    def test_inkling_requires_two_observations_in_each_half_for_each_phrase(self):
        class Scores:
            def span(self, uid, start, stop):
                return -0.2 if uid != "missing" else None

        spans = [["one", 0, 2], ["two", 0, 2]]
        markers = [
            {"channel": "traces", "midpoint": -0.5, "halves": [spans, spans]}
            for _ in range(3)
        ]
        self.assertEqual(inkling_vote(Scores(), markers), 1)
        markers[2]["halves"] = [spans, [["missing", 0, 2], ["two", 0, 2]]]
        self.assertEqual(inkling_vote(Scores(), markers), 0)

    def test_large_channel_uses_its_frozen_spans_on_target_trace(self):
        markers = json.loads((HERE / "large_markers.json").read_text())
        boundaries = {}
        for marker in markers:
            for half in marker["halves"]:
                for uid, start, stop in half:
                    boundaries.setdefault(uid, set()).update((start, stop))
        ends = [end for values in boundaries.values() for end in sorted(values) if end]
        offsets = np.cumsum([0, *(len(v - {0}) for v in boundaries.values())])
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            np.savez(
                folder / "target.npz",
                uid=list(boundaries),
                off=offsets,
                ends=ends,
                lp=np.zeros(len(ends)),
            )
            students = {"target": {"repo": "r", "family": "w70", "split": "private"}}
            baseline = grid(np.full((4, 8), 0.2))
            result = build(
                {"r": baseline}, students, folder, folder, [], False, channels=["large"]
            )
            expected = adjust(baseline, {"large": [1]})
            self.assertEqual(result, {"r": expected})

    def test_public_keys_and_discovery_rows_do_not_enter_validation(self):
        private = {"repo": "private", "split": "private", "family": "apt"}
        public = {"repo": "public", "split": "public", "family": "g12"}
        students = {"apt-key": private, "378bfb1c": public}
        numeric = grid(np.full((4, 8), 0.125))
        amounts = json.loads(json.dumps(numeric))
        amounts["math"]["large"] = {"mean": 50.0, "variance": 0.0}
        production = {"private": numeric, "public": amounts}
        missing = Path("no-score-files-needed")
        self.assertEqual(
            build(production, students, missing, missing, [], False), production
        )
        self.assertEqual(
            build({"public": numeric}, students, missing, missing, [], True),
            {"public": numeric},
        )
        with self.assertRaisesRegex(ValueError, "numeric"):
            build({"public": amounts}, students, missing, missing, [], True)
