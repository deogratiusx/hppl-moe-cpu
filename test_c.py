import os
import unittest
from unittest.mock import patch

import bench
import c_parallel as c
import controls
from core import Store, load_weights, tiny


class ThreadTests(unittest.TestCase):
    def test_schedules(self):
        for workload in ("mixed", "half", "shared"):
            case = tiny(workload, 8, 3, "dev")
            store = Store(load_weights("tiny"), 4)
            expected = controls.group(case, store)
            count = sum(store.counts)
            for schedule in ("balanced", "round_robin"):
                for p in (1, 2, 4, 8):
                    with (
                        self.subTest(workload=workload, schedule=schedule, workers=p),
                        patch.dict(
                            os.environ, MOE_WORKERS=str(p), MOE_SCHEDULE=schedule
                        ),
                    ):
                        for _ in range(10):
                            store.reset()
                            bench.validate(c.solve(case, store), expected)
                            self.assertEqual(sum(store.counts), count)
                            self.assertEqual(
                                sum(v > 0 for v in store.counts), min(p, 4)
                            )

    def test_assignments(self):
        ids = tiny("half", 8, 1, "dev").ids[0]
        for mode in ("balanced", "round_robin"):
            batches = c.partition(ids, 4, mode)
            owners = [e for batch in batches for e, _ in batch]
            self.assertCountEqual(owners, set(ids.flat))
            targets = [
                (i, k, e) for batch in batches for e, pairs in batch for i, k in pairs
            ]
            self.assertCountEqual(
                targets, [(i, k, ids[i, k]) for i in range(8) for k in range(8)]
            )

    def test_worker_errors_propagate(self):
        with (
            patch.dict(os.environ, MOE_WORKERS="2"),
            patch.object(c, "project", side_effect=RuntimeError("worker")),
        ):
            with self.assertRaisesRegex(RuntimeError, "worker"):
                c.solve(tiny("mixed", 1, 1, "dev"), Store(load_weights("tiny"), 2))


if __name__ == "__main__":
    unittest.main()
