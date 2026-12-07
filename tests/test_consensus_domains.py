import unittest

import numpy as np

from experiments.best_overall.consensus_domains import build, reorder
from experiments.prompt_swap.domain_allocation import TEACHERS, grid


class ConsensusDomainTests(unittest.TestCase):
    def test_reversal_requires_both_panels_and_respects_existing_sibling_cap(self):
        base = np.tile([[0.05], [0.2], [0.3], [0.4]], (1, len(TEACHERS)))
        large, large3, beam, ergo = map(
            TEACHERS.index, ("large", "large3", "beam", "ergo")
        )
        base[:, large] = 0.02
        base[0, large] = 0.1  # An existing 0.05 Large3 cap above other Large values.
        halves = np.repeat(base[None, :, :], 2, axis=0)
        halves[:, :, beam] = halves[:, :, large3] = [0.99, 0.8, 0.2, 0.01]
        halves[0, :, ergo] = [0.99, 0.8, 0.2, 0.01]
        out = reorder(base, halves[0], halves[1])
        np.testing.assert_array_equal(out[:, beam], base[::-1, beam])
        np.testing.assert_array_equal(np.delete(out, beam, 1), np.delete(base, beam, 1))
        np.testing.assert_array_equal(np.sort(out, axis=0), np.sort(base, axis=0))

    def test_validation_excludes_answer_keys_and_duplicate_panels(self):
        students = {
            "target": {"repo": "target", "split": "public", "family": "oss"},
            "other": {"repo": "other", "split": "public", "family": "g12"},
        }
        rows = grid(np.full((4, len(TEACHERS)), 0.3))
        base = {"target": rows, "other": rows}
        zero = {"target": rows}
        one = {"target": grid(np.full((4, len(TEACHERS)), 0.4))}
        self.assertEqual(build(base, students, zero, one, held_out=True), base)
        with self.assertRaisesRegex(ValueError, "identical"):
            build(base, students, zero, zero, held_out=True)
        amounts = {k: dict(v) for k, v in rows.items()}
        amounts["math"]["beam"] = {"mean": 250, "variance": 0}
        with self.assertRaisesRegex(ValueError, "numeric"):
            build(dict(base, other=amounts), students, zero, one, held_out=True)
        with self.assertRaisesRegex(ValueError, "cohort"):
            build(base, students, {}, one, held_out=True)
