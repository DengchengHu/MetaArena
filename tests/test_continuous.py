import unittest

from metaarena.experiment import compare, valid_logistics
from metaarena.orders import generate_order
from metaarena.simulation import CONTINUOUS_PLAN, ORE_PER_ALLOY, Simulation


class ContinuousDispatchTest(unittest.TestCase):
    def test_modes_share_prefix_and_continuous_saves_a_missed_order(self):
        scenario = generate_order(1)
        episodes = compare(scenario, record=True)["episodes"]
        baseline = episodes["rule"]
        ongoing = episodes[CONTINUOUS_PLAN]
        prefix_end = scenario.incident_tick + 1
        self.assertEqual(baseline["frames"][:prefix_end], ongoing["frames"][:prefix_end])
        self.assertFalse(baseline["result"]["success"])
        self.assertTrue(ongoing["result"]["success"])
        self.assertLess(ongoing["result"]["processor_starved_ticks"],
                        baseline["result"]["processor_starved_ticks"])
        self.assertTrue(any(frame["robots"][0]["cargo"] for frame in ongoing["frames"]))
        self.assertTrue(any(frame["robots"][1]["task"] == "mine" for frame in ongoing["frames"]))
        self.assertGreater(ongoing["result"]["processor_batch_waits"], 0)

    def test_batch_wait_is_distinct_from_stock_starvation(self):
        scenario = generate_order(1)
        sim = Simulation(scenario)
        while sim.tick < scenario.incident_tick:
            sim.step()
        sim.step(CONTINUOUS_PLAN)
        while not sim.finished:
            previous = sim.processor_batch_waits
            sim.step()
            if sim.processor_batch_waits > previous:
                self.assertEqual(sim.robots[2].task, "wait_batch")
                self.assertGreaterEqual(sim.stock, ORE_PER_ALLOY)
        self.assertGreater(sim.processor_batch_waits, 0)
        self.assertTrue(valid_logistics(scenario))
        self.assertTrue(valid_logistics(generate_order(0, "holdout")))
