"""Offline checks for the grouping schedules. Run python -m unittest tests.test_b."""

import unittest
from unittest.mock import patch

import numpy as np

import b_group
import controls
from core import Case, Store, as_bf16, freeze, load_weights, project, tiny


class GroupingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.weights = load_weights("tiny")

    def check_output(self, case, solver, expected_expansions):
        gold = controls.serial(case, Store(self.weights, 1))
        store = Store(self.weights, 1)
        actual = solver(case, store)
        self.assertEqual(actual.shape, case.x.shape)
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.isfinite(actual).all())
        np.testing.assert_allclose(actual, gold, atol=2e-5, rtol=2e-5, equal_nan=False)
        self.assertEqual(store.counts, [expected_expansions])
        return actual

    def test_stable_plan_is_a_permutation(self):
        ids = np.array([[2, 0, 1], [1, 2, 0]])
        experts, rows, positions, ends = b_group.make_plan(ids)
        flat = rows * ids.shape[1] + positions
        np.testing.assert_array_equal(flat, [1, 5, 2, 3, 0, 4])
        np.testing.assert_array_equal(np.sort(flat), np.arange(ids.size))
        np.testing.assert_array_equal(ids[rows, positions], experts)
        np.testing.assert_array_equal(experts, [0, 0, 1, 1, 2, 2])
        self.assertEqual(ends, [2, 4, 6])

    def test_different_order_and_unnormalized_gates(self):
        x = tiny("mixed", 4, 1, "dev").x[:, :2]
        ids = np.array([[[2, 0, 1], [1, 2, 0]]], dtype=np.int32)
        gates = np.array([[[0.1, 0.6, 0.5], [0.9, 0.2, 0.3]]], dtype=np.float32)
        case = freeze(Case(x, ids, gates))
        for solver in (b_group.solve, b_group.solve_sorted):
            self.check_output(case, solver, 3)

    def test_hand_computed_weighted_sum(self):
        # For x = [1, z], GELU(10) rounds to 10 in FP32. The three
        # experts return 10*z times [1, 0], [0, 1] and [1, 1], respectively.
        gate_up = np.tile(np.diag([10, 1]).astype(np.float32), (3, 1, 1))
        down = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.float32)[..., None]
        weights = as_bf16(gate_up), as_bf16(down)
        case = freeze(
            Case(
                np.array([[[1, 2], [1, -1]]], dtype=np.float32),
                np.array([[[2, 0, 1], [1, 2, 0]]], dtype=np.int32),
                np.array([[[0.5, 0.25, 0.75], [0.5, 0.25, 0.125]]], dtype=np.float32),
            )
        )
        expected = np.array([[[15, 25], [-3.75, -7.5]]], dtype=np.float32)
        for solver in (b_group.solve, b_group.solve_sorted):
            store = Store(weights, 8)
            actual = solver(case, store)
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
            self.assertEqual(store.counts, [3] + [0] * 7)

    def test_strided_inputs_and_128_experts(self):
        raw = tiny("mixed", 8, 3, "dev")
        distinct = np.arange(1, 128, 2, dtype=np.int32).reshape(8, 8)
        overlap = distinct.copy()
        overlap[:, :2] = [0, 2]  # Two shared experts and 48 singletons.
        rotated = np.stack([np.roll(distinct[-1], i) for i in range(8)])
        ids = np.stack([overlap, rotated, distinct])
        inputs = raw.x[..., ::2], ids[..., ::-1], raw.gates[..., ::-1]
        saved = [a.copy() for a in inputs]
        case = freeze(Case(*inputs))
        rng = np.random.default_rng(29)
        weights = tuple(
            as_bf16(rng.standard_normal(shape, dtype=np.float32) / 10)
            for shape in ((128, 64, 64), (128, 64, 32))
        )
        expected = controls.serial(case, Store(weights, 1))
        for solver in (b_group.solve_sorted, b_group.solve):
            store = Store(weights, 1)
            actual = solver(case, store)
            np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-5)
            if solver is b_group.solve_sorted:
                self.assertEqual(store.counts, [50 + 8 + 64])
            for array, original in zip(inputs, saved):
                self.assertFalse(array.flags.writeable)
                np.testing.assert_array_equal(array, original)

    def test_single_row_skips_sorting(self):
        case = tiny("mixed", 1, 6, "dev")
        with patch.object(b_group, "make_plan", side_effect=AssertionError):
            self.check_output(case, b_group.solve, 48)
        self.check_output(case, b_group.solve_sorted, 48)

    def test_shared_processes_every_row_and_reloads_each_step(self):
        case = tiny("shared", 8, 6, "dev")
        with patch.object(b_group, "project", wraps=project) as calls:
            self.check_output(case, b_group.solve, 48)
        self.assertEqual(len(calls.call_args_list), 48)
        self.assertTrue(all(c.args[0].shape == (8, 128) for c in calls.call_args_list))

    def test_one_slot_with_singletons_and_repeated_experts(self):
        for batch in (1, 4, 8):
            for workload in ("mixed", "half", "shared"):
                with self.subTest(batch=batch, workload=workload):
                    case = tiny(workload, batch, 6, "dev")
                    expansions = sum(np.unique(step).size for step in case.ids)
                    self.check_output(case, b_group.solve_sorted, expansions)
                    self.check_output(case, b_group.solve, expansions)

    def test_decision_is_local_to_each_step(self):
        raw = tiny("mixed", 4, 3, "dev")
        ids = np.tile(np.arange(16, dtype=np.int32).reshape(2, 8), (3, 1, 1))
        ids[1, 1, -1] = 0  # One repeat, R = 16/15.
        ids[2, 1] = ids[2, 0, ::-1]  # R = 2.
        case = freeze(Case(raw.x[:, :2], ids, raw.gates[:, :2]))
        self.assertEqual(
            [b_group.should_group(step, 1.10) for step in ids], [False, False, True]
        )
        self.check_output(case, b_group.solve_sorted, 16 + 15 + 8)
        with patch.object(b_group, "MIN_REUSE", 1.10):
            self.check_output(case, b_group.solve, 16 + 16 + 8)


if __name__ == "__main__":
    unittest.main()
