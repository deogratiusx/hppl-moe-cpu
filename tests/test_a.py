import unittest
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

import a_cache
import controls
from core import Case, Store, load_weights, tiny


def reference_lru(ids, capacity):
    resident = []
    misses = 0
    for e in ids:
        if e in resident:
            resident.remove(e)
        else:
            misses += 1
            if len(resident) == capacity:
                resident.pop(0)
        resident.append(e)
    return misses


class TestCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.packed = load_weights("tiny")

    def test_manual(self):
        ids = [1, 2, 1, 3, 1, 2]
        self.assertEqual(reference_lru(ids, 2), 4)
        p = a_cache.CachePolicy(2)
        p.begin_step(0)
        self.assertEqual(
            [p.access(e)[1] for e in ids], [False, False, True, False, True, False]
        )
        self.assertEqual(list(p.resident), [1, 2])

    def test_tie_break_and_aging(self):
        p = a_cache.CachePolicy(2, aging_steps=2, adaptive=False)
        p.begin_step(0)
        p.access(1)
        p.access(2)
        p.access(3)
        self.assertEqual(list(p.resident), [2, 3])
        p.access(2)
        p.begin_step(1)
        p.begin_step(2)
        self.assertEqual(p.freq, {2: 1})

    def test_adaptive_switch_is_causal(self):
        p = a_cache.CachePolicy(2)
        p.begin_step(0)
        for e in [0, 1, 0, 1]:
            p.access(e)
        p.begin_step(1)
        self.assertTrue(p.use_lru)
        for e in [2, 3, 4]:
            p.access(e)
        p.begin_step(2)
        self.assertFalse(p.use_lru)

    def test_numerics_and_reset(self):
        with threadpool_limits(limits=1, user_api="blas"):
            for capacity in [1, 2, 4, 8, 16, 32]:
                for batch in [1, 8]:
                    for workload in ["mixed", "shared"]:
                        with self.subTest(
                            capacity=capacity, batch=batch, workload=workload
                        ):
                            case = tiny(workload, batch, 3, "dev")
                            store = Store(self.packed, capacity)
                            gold = controls.serial(case, store)
                            counts = []
                            for _ in range(2):
                                store.reset()
                                y = a_cache.solve(case, store)
                                np.testing.assert_array_equal(y, gold)
                                counts.append(sum(store.counts))
                            self.assertEqual(counts[0], counts[1])
                            if capacity >= 16:
                                self.assertEqual(counts[0], len(set(case.ids.flat)))
                            store.reset()
                            y = a_cache.solve_lru(case, store)
                            np.testing.assert_array_equal(y, gold)
                            self.assertEqual(
                                sum(store.counts),
                                reference_lru(case.ids.flat, capacity),
                            )

    def test_project_order(self):
        case = tiny("mixed", 4, 2, "dev")
        store = Store(self.packed, 4)
        with threadpool_limits(limits=1, user_api="blas"):
            with patch("a_cache.project", wraps=a_cache.project) as call:
                a_cache.solve(case, store)
            self.assertEqual(call.call_count, case.ids.size)
            for n, args in enumerate(call.call_args_list):
                t, i, _ = np.unravel_index(n, case.ids.shape)
                np.testing.assert_array_equal(args.args[0], case.x[t, i])

    def test_prefix_independence(self):
        case = tiny("mixed", 8, 5, "dev")
        prefix = Case(case.x[:3], case.ids[:3], case.gates[:3])
        with threadpool_limits(limits=1, user_api="blas"):
            store = Store(self.packed, 8)
            expected = a_cache.solve(prefix, store)
            store.reset()
            actual = a_cache.solve(case, store)
        np.testing.assert_array_equal(expected, actual[:3])


if __name__ == "__main__":
    unittest.main()
