"""Regression checks for token alignment, sign, and the probability update."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

from experiments.matched_trace.evaluate import TEACHERS, grid, update_pair
from experiments.matched_trace.matched_trace import Scores, compare, make_forks


class MatchedTraceTest(unittest.TestCase):
    def test_common_token_is_skipped_and_rows_are_joined_by_uid(self):
        tok = Tokenizer(
            models.WordLevel(
                {"[UNK]": 0, "we": 1, "add": 2, "subtract": 3}, unk_token="[UNK]"
            )
        )
        tok.pre_tokenizer = pre_tokenizers.Whitespace()
        rows = {
            "p": {
                teacher: {
                    "uid": teacher,
                    "prompt": "Compute",
                    "source": "test",
                    "resp": text,
                }
                for teacher, text in (("large", "we add"), ("beam", "we subtract"))
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            base_path, student_path = [Path(tmp) / n for n in ("base.npz", "s.npz")]
            np.savez(
                base_path,
                uid=["large", "beam"],
                off=[0, 2, 4],
                ends=[2, 6, 2, 11],
                lp=[-1.0, -2.0, -1.0, -1.0],
                n_prompt=[4, 4],
            )
            np.savez(
                student_path,
                uid=["beam", "large"],
                off=[0, 2, 4],
                ends=[2, 11, 2, 6],
                lp=[-3.0, -2.0, -3.0, -0.5],
                n_prompt=[4, 4],
            )
            base, student = Scores(base_path), Scores(student_path)
            forks = make_forks(rows, base, tok)
            self.assertEqual([f.depth for f in forks], [1])
            stats = compare(forks, base, student)
            expected = 1 / (1 + math.exp(-1.5)) - 1 / (1 + math.exp(1))
            self.assertAlmostEqual(stats["fork"][0], expected)
            self.assertEqual(stats["first_token"][0], 0.0)
            reverse = make_forks(rows, base, tok, ("beam", "large"))
            self.assertAlmostEqual(
                compare(reverse, base, student)["fork"][0], -stats["fork"][0]
            )
            student.ends[1] += 1
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                compare(forks, base, student)

    def test_update_preserves_pair_mass_bounds_and_left_right_symmetry(self):
        for large in (0.0, 0.1, 0.83, 1.0):
            for beam in (0.0, 0.1, 0.83, 1.0):
                self.assertEqual(update_pair(large, beam, 0.5, 0.8), (large, beam))
                new_l, new_b = update_pair(large, beam, 0.9, 0.8)
                self.assertAlmostEqual(new_l + new_b, large + beam)
                self.assertTrue(0 <= new_l <= 1 and 0 <= new_b <= 1)
                right, left = update_pair(beam, large, 0.1, 0.8)
                self.assertAlmostEqual(new_l, left, places=4)
                self.assertAlmostEqual(new_b, right, places=4)

    def test_cached_grids_are_read_with_the_nine_teacher_layout(self):
        # The replayed forecasts predate llama405's removal (see evaluate.TEACHERS).
        p = np.arange(36, dtype=float).reshape(4, 9) / 100
        body = grid(p)
        self.assertEqual(list(body["math"]), TEACHERS)
        self.assertEqual(body["reasoning"]["llama405"], 0.07)
        self.assertEqual(body["reasoning"]["nemotron"], 0.08)
        with self.assertRaisesRegex(ValueError, "Expected a 4 x 9 grid"):
            grid(p[:, :8])


if __name__ == "__main__":
    unittest.main()
