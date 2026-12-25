import unittest
from dataclasses import replace

from metaarena.dispatch import CarrierAction, GathererAction, dispatch_rule
from metaarena.experiment import compare
from metaarena.orders import generate_order
from metaarena.simulation import CONTINUOUS_PLAN, Simulation


class AgentInterfaceTest(unittest.TestCase):
    def test_explicit_actions_match_builtin_rule_on_each_tick(self):
        for split, seed in (("play", 1), ("holdout", 0)):
            with self.subTest(split=split, seed=seed):
                scenario = generate_order(seed, split)
                expected = compare(scenario, record=True)["episodes"][CONTINUOUS_PLAN]["frames"]
                sim = Simulation(scenario)
                while not sim.finished:
                    self.assertEqual(sim.snapshot(), expected[sim.tick])
                    if sim.incident:
                        observations = sim.dispatch_observations()
                        plan = CONTINUOUS_PLAN if sim.plan is None else None
                        sim.step(plan, actions=dispatch_rule(observations))
                        self.assertEqual(observations.gatherer.shared.ticks_left,
                                         scenario.duration - sim.tick + 1)
                    else:
                        sim.step()
                self.assertEqual(sim.snapshot(), expected[-1])

    def test_alternative_valid_action_reaches_the_simulation(self):
        sim = Simulation(generate_order(1))
        while not sim.incident:
            sim.step()
        actions = dispatch_rule(sim.dispatch_observations())
        self.assertIsNot(actions.carrier, CarrierAction.MINE)
        sim.step(CONTINUOUS_PLAN, actions=replace(actions, carrier=CarrierAction.MINE))
        self.assertEqual(sim.robots[1].task, "mine")

    def test_actions_cannot_switch_a_loaded_robot_or_partially_start_dispatch(self):
        sim = Simulation(generate_order(1))
        with self.assertRaisesRegex(ValueError, "after the incident"):
            sim.step(actions=dispatch_rule(sim.dispatch_observations()))
        self.assertEqual(sim.tick, 0)
        while not sim.incident:
            sim.step()

        before = sim.snapshot()
        actions = dispatch_rule(sim.dispatch_observations())
        with self.assertRaisesRegex(ValueError, "own action set"):
            sim.step(CONTINUOUS_PLAN, actions=replace(actions, gatherer=CarrierAction.MINE))
        self.assertEqual(sim.snapshot(), before)

        with self.assertRaisesRegex(ValueError, "carrying ore"):
            sim.step(CONTINUOUS_PLAN, actions=replace(actions, gatherer=GathererAction.DELIVER))
        self.assertEqual(sim.snapshot(), before)

        sim.step(CONTINUOUS_PLAN)
        while not sim.dispatch_observations().carrier.cargo:
            sim.step()
        before = sim.snapshot()
        actions = dispatch_rule(sim.dispatch_observations())
        self.assertIs(actions.carrier, CarrierAction.DELIVER)
        with self.assertRaisesRegex(ValueError, "carrying ore"):
            sim.step(actions=replace(actions, carrier=CarrierAction.MINE))
        self.assertEqual(sim.snapshot(), before)
