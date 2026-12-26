import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from metaarena.orders import generate_order


HAS_TRAINING_DEPS = all(find_spec(name) for name in ("numpy", "torch", "gymnasium", "pettingzoo"))
if HAS_TRAINING_DEPS:
    import torch
    from torch.distributions import Categorical

    from metaarena.ippo import (
        PPOConfig, RolloutCollector, generalized_advantage, greedy_actions, load_checkpoint,
        make_models, policy_actions, ppo_loss, save_checkpoint,
    )
    from metaarena.learning_env import AGENTS, DispatchEnv, production_potential
    from metaarena.train_ippo import train


@unittest.skipUnless(HAS_TRAINING_DEPS, "optional IPPO dependencies are unavailable")
class IPPOTest(unittest.TestCase):
    def test_rule_rollout_starts_at_incident_and_rewards_new_alloy_only(self):
        scenario = generate_order(1)
        env = DispatchEnv([scenario])
        observations, _ = env.reset(seed=0)
        start = env.initial_alloy
        self.assertEqual(env.sim.tick, scenario.incident_tick)
        total_reward = 0
        while env.agents:
            actions = env.rule_action_ids()
            for agent, action in actions.items():
                self.assertTrue(observations[agent]["action_mask"][action])
            observations, rewards, terminations, truncations, _ = env.step(actions)
            self.assertEqual(len(set(rewards.values())), 1)
            self.assertFalse(any(truncations.values()))
            self.assertEqual(all(terminations.values()), not env.agents)
            total_reward += rewards[AGENTS[0]]
        self.assertEqual(env.result().alloy, 17)
        self.assertEqual(total_reward, 17 - start)

    def test_advantages_do_not_cross_deadlines_but_bootstrap_at_rollout_cut(self):
        rewards = torch.tensor([[1.0], [2.0], [3.0]])
        values = torch.tensor([[0.5], [1.5], [2.5]])
        terminal = torch.tensor([[False], [True], [False]])
        advantage, targets = generalized_advantage(
            rewards, values, terminal, torch.tensor([4.0]), PPOConfig(gamma=0.5, gae_lambda=1.0)
        )
        torch.testing.assert_close(targets.flatten(), torch.tensor([2.0, 2.0, 5.0]))
        torch.testing.assert_close(advantage.flatten(), torch.tensor([1.5, 0.5, 2.5]))

    def test_policy_loss_omits_forced_moves_while_critic_uses_their_reward(self):
        logits = torch.zeros((2, 2), requires_grad=True)
        values = torch.zeros(2, requires_grad=True)
        choices = torch.tensor([True, False])
        mask = torch.tensor([[True, True], [True, False]])
        distribution = Categorical(logits=logits.masked_fill(~mask, -torch.inf))
        actions = torch.zeros(2, dtype=torch.long)
        loss, _, _ = ppo_loss(
            distribution, values, actions, distribution.log_prob(actions).detach(),
            torch.ones(2), torch.ones(2), choices, PPOConfig(),
        )
        policy_grad, value_grad = torch.autograd.grad(loss, (logits, values))
        self.assertTrue(torch.isfinite(policy_grad).all())
        self.assertTrue(policy_grad[0].abs().sum() > 0)
        torch.testing.assert_close(policy_grad[1], torch.zeros(2))
        self.assertNotEqual(value_grad[1].item(), 0)

    def test_untrained_checkpoint_roundtrip_preserves_legal_actions(self):
        env = DispatchEnv([generate_order(1)])
        observations, _ = env.reset(seed=0)
        models = make_models()
        expected = greedy_actions(models, observations)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "untrained.pt"
            save_checkpoint(path, models, {"steps": 0})
            loaded, metadata = load_checkpoint(path)
            self.assertEqual(metadata["steps"], 0)
            self.assertEqual(greedy_actions(loaded, observations), expected)
        self.assertTrue(all(observations[agent]["action_mask"][action]
                            for agent, action in expected.items()))

    def test_potential_shaping_preserves_discounted_return_up_to_start_offset(self):
        scenario = generate_order(1)
        gamma = 0.99
        base = DispatchEnv([scenario])
        shaped = DispatchEnv([scenario], shaping_gamma=gamma)
        base.reset(seed=0)
        shaped.reset(seed=0)
        initial_potential = production_potential(shaped.sim)
        discounted_difference = 0.0
        discount = 1.0
        while base.agents:
            actions = base.rule_action_ids()
            _, base_reward, _, _, _ = base.step(actions)
            _, shaped_reward, _, _, _ = shaped.step(actions)
            discounted_difference += discount * (shaped_reward["gatherer"] - base_reward["gatherer"])
            discount *= gamma
        self.assertEqual(base.result(), shaped.result())
        self.assertEqual(production_potential(shaped.sim), 0.0)
        self.assertAlmostEqual(discounted_difference, -initial_potential, places=8)

    def test_single_role_sampling_and_evaluation_use_rule_teammates(self):
        env = DispatchEnv([generate_order(1)])
        collector = RolloutCollector([env], seed=0, policy_roles=("gatherer",))
        models = make_models()
        with patch.object(models["carrier"], "forward", side_effect=AssertionError("carrier sampled")):
            with patch.object(models["processor"], "forward",
                              side_effect=AssertionError("processor sampled")):
                rollout = collector.collect(models, timesteps=4)
                self.assertEqual(tuple(rollout.roles), ("gatherer",))
                rule = env.rule_action_ids()
                actions, _ = policy_actions(
                    models, collector.observations[0], ("gatherer",), rule,
                    generator=torch.Generator().manual_seed(0),
                )
        self.assertEqual(actions["carrier"], rule["carrier"])
        self.assertEqual(actions["processor"], rule["processor"])

    def test_checkpoint_schedule_hits_exact_steps_with_partial_rollouts(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            args = SimpleNamespace(
                steps=10, envs=2, rollout=3, checkpoint_every=4, start_seed=0, count=2,
                experiment="C", output=output, seed=42,
            )
            with patch("metaarena.train_ippo.update_ippo", return_value={}) as update:
                train(args)
            self.assertEqual(update.call_count, 3)
            for call in update.call_args_list:
                self.assertEqual(tuple(call.args[1]), ("gatherer",))
                self.assertEqual(tuple(call.args[2].roles), ("gatherer",))
            snapshots = sorted((output / "snapshots").glob("*.pt"))
            self.assertEqual([path.stem for path in snapshots],
                             ["step-000000", "step-000004", "step-000008", "step-000010"])
            _, metadata = load_checkpoint(output / "checkpoint.pt")
            self.assertEqual(metadata["steps"], 10)
            self.assertEqual(metadata["policy_roles"], ["gatherer"])
            self.assertEqual(metadata["reward"], "potential")
