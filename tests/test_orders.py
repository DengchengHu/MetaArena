import unittest

from metaarena.experiment import compare
from metaarena.orders import LAYOUTS, MAX_SEED, generate_order, parse_seed, run_batch
from metaarena.simulation import PLANS


class SeededOrdersTest(unittest.TestCase):
    def test_seed_recreates_order_and_every_frame(self):
        first = generate_order(0)
        second = generate_order(0)
        self.assertEqual(first, second)
        self.assertEqual(compare(first, record=True), compare(second, record=True))

    def test_seed_parser_and_batch_upper_boundary(self):
        self.assertEqual(parse_seed(str(MAX_SEED)), MAX_SEED)
        self.assertEqual(run_batch(MAX_SEED, 1)["orders"][0]["seed"], MAX_SEED)
        for invalid in ("", "-1", str(MAX_SEED + 1), "12.5", "１０"):
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                parse_seed(invalid)
        with self.assertRaises(ValueError):
            run_batch(MAX_SEED, 2)

    def test_layout_split_and_both_winning_plans(self):
        self.assertTrue(set(LAYOUTS["play"]).isdisjoint(LAYOUTS["holdout"]))
        for split in LAYOUTS:
            with self.subTest(split=split):
                report = run_batch(0, 12, split)
                self.assertGreater(report["unique_conditions"], 1)
                self.assertTrue(all(report["wins_by_plan"][plan] > 0 for plan in PLANS))
                for row in report["orders"]:
                    winner = row["winning_plan"]
                    other = PLANS[1 - PLANS.index(winner)]
                    results = row["results"]
                    self.assertIn(row["scenario"]["backup"], LAYOUTS[split])
                    self.assertTrue(results[winner]["success"])
                    self.assertFalse(results[other]["success"])
                    self.assertGreater(results[winner]["recovery_alloy"],
                                       results[other]["recovery_alloy"])
                    self.assertGreater(results[winner]["first_backup_delivery_tick"],
                                       row["scenario"]["incident_tick"])
