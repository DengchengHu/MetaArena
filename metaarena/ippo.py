"""CPU Independent PPO for the three dispatch roles."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Categorical

from .dispatch import GathererAction
from .experiment import Result
from .learning_env import ACTIONS, AGENTS, FEATURES, DispatchEnv


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    entropy_weight: float = 0.01
    value_weight: float = 0.5
    epochs: int = 4
    minibatch_size: int = 256
    max_grad_norm: float = 0.5


class ActorCritic(nn.Module):
    def __init__(self, agent: str):
        super().__init__()
        self.features = nn.Sequential(
            nn.Linear(len(FEATURES[agent]), 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh()
        )
        self.actor = nn.Linear(64, len(ACTIONS[agent]))
        self.critic = nn.Linear(64, 1)

    def forward(self, observations: Tensor, masks: Tensor) -> tuple[Categorical, Tensor]:
        features = self.features(observations)
        logits = self.actor(features).masked_fill(~masks, -torch.inf)
        return Categorical(logits=logits), self.critic(features).squeeze(-1)


def make_models() -> nn.ModuleDict:
    return nn.ModuleDict({agent: ActorCritic(agent) for agent in AGENTS})


def stack_observations(observations: list[dict], agent: str) -> tuple[Tensor, Tensor]:
    features = np.stack([frame[agent]["observation"] for frame in observations])
    masks = np.stack([frame[agent]["action_mask"] for frame in observations])
    return torch.from_numpy(features), torch.from_numpy(masks).bool()


@dataclass
class RoleRollout:
    observations: Tensor
    masks: Tensor
    actions: Tensor
    log_probs: Tensor
    values: Tensor


@dataclass
class Rollout:
    roles: dict[str, RoleRollout]
    rewards: Tensor
    terminals: Tensor
    next_values: dict[str, Tensor]
    episodes: list[Result]


class RolloutCollector:
    def __init__(self, envs: list[DispatchEnv], seed: int, policy_roles: tuple[str, ...] = AGENTS):
        self.envs = envs
        self.policy_roles = policy_roles
        self.rule_roles = tuple(agent for agent in AGENTS if agent not in policy_roles)
        self.observations = [env.reset(seed=seed + i)[0] for i, env in enumerate(envs)]

    @torch.no_grad()
    def collect(self, models: nn.ModuleDict, timesteps: int) -> Rollout:
        count = len(self.envs)
        shape = (timesteps, count)
        roles = {
            agent: RoleRollout(
                torch.empty((*shape, len(FEATURES[agent]))),
                torch.empty((*shape, len(ACTIONS[agent])), dtype=torch.bool),
                torch.empty(shape, dtype=torch.long),
                torch.empty(shape),
                torch.empty(shape),
            )
            for agent in self.policy_roles
        }
        rewards = torch.empty(shape)
        terminals = torch.empty(shape, dtype=torch.bool)
        episodes = []
        for step in range(timesteps):
            sampled_actions = {}
            for agent, buffer in roles.items():
                features, masks = stack_observations(self.observations, agent)
                distribution, values = models[agent](features, masks)
                actions = distribution.sample()
                buffer.observations[step] = features
                buffer.masks[step] = masks
                buffer.actions[step] = actions
                buffer.log_probs[step] = distribution.log_prob(actions)
                buffer.values[step] = values
                sampled_actions[agent] = actions.tolist()

            for index, env in enumerate(self.envs):
                actions = {agent: sampled_actions[agent][index] for agent in self.policy_roles}
                if self.rule_roles:
                    rule = env.rule_action_ids()
                    actions.update((agent, rule[agent]) for agent in self.rule_roles)
                observations, reward, terminated, truncated, _ = env.step(actions)
                if any(truncated.values()):
                    raise RuntimeError("Dispatch rollouts expect only natural order deadlines")
                terminal = terminated[AGENTS[0]]
                rewards[step, index] = reward[AGENTS[0]]
                terminals[step, index] = terminal
                if terminal:
                    episodes.append(env.result())
                    observations, _ = env.reset()
                self.observations[index] = observations

        next_values = {
            agent: models[agent](*stack_observations(self.observations, agent))[1]
            for agent in self.policy_roles
        }
        return Rollout(roles, rewards, terminals, next_values, episodes)


def generalized_advantage(
    rewards: Tensor, values: Tensor, terminals: Tensor, next_value: Tensor, config: PPOConfig
) -> tuple[Tensor, Tensor]:
    advantages = torch.empty_like(rewards)
    carry = torch.zeros_like(next_value)
    for step in reversed(range(len(rewards))):
        ongoing = ~terminals[step]
        delta = rewards[step] + config.gamma * ongoing * next_value - values[step]
        carry = delta + config.gamma * config.gae_lambda * ongoing * carry
        advantages[step] = carry
        next_value = values[step]
    return advantages, advantages + values


def ppo_loss(
    distribution: Categorical, values: Tensor, actions: Tensor, old_log_probs: Tensor,
    advantages: Tensor, targets: Tensor, choices: Tensor, config: PPOConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    log_ratio = distribution.log_prob(actions) - old_log_probs
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - config.clip, 1.0 + config.clip)
    count = choices.sum().clamp_min(1)
    policy_loss = -torch.minimum(ratio * advantages, clipped * advantages)[choices].sum() / count
    entropy = distribution.entropy()[choices].sum() / count
    value_loss = (values - targets).square().mean()
    loss = policy_loss + config.value_weight * value_loss - config.entropy_weight * entropy
    return loss, policy_loss, value_loss


def update_ippo(
    models: nn.ModuleDict, optimizers: dict, rollout: Rollout, config: PPOConfig
) -> dict:
    metrics = {}
    for agent, role in rollout.roles.items():
        advantages, targets = generalized_advantage(
            rollout.rewards, role.values, rollout.terminals, rollout.next_values[agent], config
        )
        observations = role.observations.flatten(0, 1)
        masks = role.masks.flatten(0, 1)
        choices = masks.sum(dim=-1) > 1
        actions = role.actions.flatten()
        old_log_probs = role.log_probs.flatten()
        advantages = advantages.flatten()
        targets = targets.flatten()
        if choices.sum() > 1:
            active_advantages = advantages[choices]
            std = active_advantages.std(unbiased=False).clamp_min(1e-8)
            advantages = (advantages - active_advantages.mean()) / std
        model, optimizer = models[agent], optimizers[agent]
        policy_losses, value_losses = [], []
        for _ in range(config.epochs):
            for indices in torch.randperm(len(actions)).split(config.minibatch_size):
                distribution, values = model(observations[indices], masks[indices])
                loss, policy_loss, value_loss = ppo_loss(
                    distribution, values, actions[indices], old_log_probs[indices],
                    advantages[indices], targets[indices], choices[indices], config,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite PPO loss for {agent}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                optimizer.step()
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))
        metrics[agent] = {
            "choice_fraction": float(choices.float().mean()),
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
        }
    return metrics


def checkpoint_schema() -> dict:
    return {
        agent: {"features": list(FEATURES[agent]), "actions": [action.value for action in ACTIONS[agent]]}
        for agent in AGENTS
    }


def save_checkpoint(path: Path, models: nn.ModuleDict, metadata: dict) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(
        {"version": 1, "schema": checkpoint_schema(), "models": models.state_dict(), "metadata": metadata},
        temporary,
    )
    temporary.replace(path)


def load_checkpoint(path: Path) -> tuple[nn.ModuleDict, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("version") != 1 or payload.get("schema") != checkpoint_schema():
        raise ValueError("Checkpoint does not match this dispatch observation and action schema")
    models = make_models()
    models.load_state_dict(payload["models"])
    return models.eval(), payload["metadata"]


@torch.no_grad()
def greedy_actions(models: nn.ModuleDict, observations: dict) -> dict:
    return policy_actions(models, observations, AGENTS, {})[0]


@torch.no_grad()
def policy_actions(
    models: nn.ModuleDict, observations: dict, policy_roles: tuple[str, ...],
    rule_actions: dict, generator: torch.Generator | None = None,
) -> tuple[dict, float]:
    actions = {agent: rule_actions[agent] for agent in AGENTS if agent not in policy_roles}
    mine_index = ACTIONS["gatherer"].index(GathererAction.MINE)
    mine_probability = float(actions.get("gatherer") == mine_index)
    for agent in policy_roles:
        distribution, _ = models[agent](*stack_observations([observations], agent))
        probabilities = distribution.probs[0]
        if generator is None:
            actions[agent] = int(distribution.logits[0].argmax())
        else:
            actions[agent] = int(torch.multinomial(probabilities, 1, generator=generator).item())
        if agent == "gatherer":
            mine_probability = float(probabilities[mine_index])
    return actions, mine_probability
