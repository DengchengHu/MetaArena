"""Headless PettingZoo environment for dispatch after primary-mine depletion."""

from random import Random
from typing import Iterable

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from .dispatch import CarrierAction, DispatchActions, GathererAction, ProcessorAction, dispatch_rule
from .experiment import Result
from .simulation import (
    CONTINUOUS_PLAN, MINE_CAPACITY, OBSERVATION_TICKS, SIZE, WAREHOUSE_CAPACITY,
    Scenario, Simulation,
)


AGENTS = ("gatherer", "carrier", "processor")
ACTIONS = {
    "gatherer": tuple(GathererAction),
    "carrier": tuple(CarrierAction),
    "processor": tuple(ProcessorAction),
}
LOADED_ACTIONS = {
    "gatherer": GathererAction.DELIVER,
    "carrier": CarrierAction.DELIVER,
    "processor": ProcessorAction.PROCESS,
}
COMMON_FEATURES = (
    "mine_x", "mine_y", "mine_stock", "warehouse_stock", "supply", "mine_to_warehouse",
    "time_left", "x", "y", "cargo", "move_cooldown",
)
FEATURES = {
    "gatherer": COMMON_FEATURES,
    "carrier": (*COMMON_FEATURES, "gatherer_eta"),
    "processor": (*COMMON_FEATURES, "delivery_due", "processing"),
}


def action_mask(agent: str, loaded: bool) -> tuple[bool, ...]:
    mandatory = LOADED_ACTIONS[agent]
    return tuple((action is mandatory) == loaded for action in ACTIONS[agent])


def production_potential(sim: Simulation) -> float:
    if sim.finished:
        return 0.0
    gatherer, carrier, processor = sim.robots
    return (
        0.02 * sim.piles[sim.active_mine]
        + 0.04 * (gatherer.cargo + carrier.cargo)
        + 0.06 * sim.stock
        + 0.08 * processor.cargo
    )


class DispatchEnv(ParallelEnv):
    metadata = {"name": "metaarena_dispatch_v0", "render_modes": []}
    render_mode = None

    def __init__(self, scenarios: Iterable[Scenario], *, shaping_gamma: float | None = None):
        self.scenarios = tuple(scenarios)
        if not self.scenarios:
            raise ValueError("Provide at least one scenario")
        if shaping_gamma is not None and not 0.0 < shaping_gamma <= 1.0:
            raise ValueError("Reward shaping requires a discount in (0, 1]")
        self.shaping_gamma = shaping_gamma
        self.possible_agents = list(AGENTS)
        self.agents = []
        self.action_spaces = {agent: spaces.Discrete(len(ACTIONS[agent])) for agent in AGENTS}
        self.observation_spaces = {
            agent: spaces.Dict({
                "observation": spaces.Box(0.0, 1.0, (len(FEATURES[agent]),), dtype=np.float32),
                "action_mask": spaces.MultiBinary(len(ACTIONS[agent])),
            })
            for agent in AGENTS
        }
        self._rng = Random()

    def action_space(self, agent):
        return self.action_spaces[agent]

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def reset(self, seed=None, options=None):
        if seed is not None:
            self._rng.seed(seed)
            for offset, space in enumerate(self.action_spaces.values()):
                space.seed(seed + offset)
        scenario = self._rng.choice(self.scenarios)
        self.sim = Simulation(scenario)
        while not self.sim.incident:
            self.sim.step()
        self.initial_alloy = self.sim.alloy
        self.recovery_alloy = 0
        self.agents = list(AGENTS)
        return self._observe(), self._infos()

    def _observe(self):
        raw = self.sim.dispatch_observations()
        shared = raw.gatherer.shared
        position_scale = SIZE - 1
        distance_scale = SIZE * 2
        supply_capacity = WAREHOUSE_CAPACITY + sum(robot.capacity for robot in self.sim.robots)
        common = (
            shared.mine[0] / position_scale,
            shared.mine[1] / position_scale,
            shared.mine_stock / MINE_CAPACITY,
            shared.warehouse_stock / WAREHOUSE_CAPACITY,
            shared.supply_including_cargo / supply_capacity,
            min(1.0, shared.mine_to_warehouse_steps / distance_scale),
            shared.ticks_left / self.sim.scenario.duration,
        )
        extra = {
            "gatherer": (),
            "carrier": (min(1.0, raw.carrier.gatherer_eta / (2 * distance_scale)),),
            "processor": (float(raw.processor.delivery_due), float(self.sim.processing)),
        }
        observations = {}
        for agent, robot in zip(AGENTS, self.sim.robots):
            x, y = robot.position
            cooldown = max(0, robot.next_move - self.sim.tick) / robot.move_ticks
            features = (*common, x / position_scale, y / position_scale,
                        robot.cargo / robot.capacity, cooldown, *extra[agent])
            observations[agent] = {
                "observation": np.asarray(features, dtype=np.float32),
                "action_mask": np.asarray(action_mask(agent, bool(robot.cargo)), dtype=np.int8),
            }
        return observations

    def _infos(self):
        return {agent: {"scenario": self.sim.scenario.name, "tick": self.sim.tick}
                for agent in AGENTS}

    def rule_action_ids(self):
        actions = dispatch_rule(self.sim.dispatch_observations())
        return {agent: ACTIONS[agent].index(getattr(actions, agent)) for agent in AGENTS}

    def step(self, actions):
        if not self.agents:
            raise RuntimeError("Reset the order before stepping")
        if set(actions) != set(AGENTS):
            raise ValueError("Provide exactly one action for each of the three robots")
        decoded = {}
        for agent, robot in zip(AGENTS, self.sim.robots):
            index = actions[agent]
            if not self.action_space(agent).contains(index) or not action_mask(
                agent, bool(robot.cargo)
            )[index]:
                raise ValueError(f"Invalid action {index!r} for {agent}")
            decoded[agent] = ACTIONS[agent][index]
        alloy_before = self.sim.alloy
        potential_before = production_potential(self.sim) if self.shaping_gamma is not None else 0.0
        plan = CONTINUOUS_PLAN if self.sim.plan is None else None
        self.sim.step(plan, actions=DispatchActions(**decoded))
        if self.sim.tick == self.sim.scenario.incident_tick + OBSERVATION_TICKS:
            self.recovery_alloy = self.sim.alloy - self.initial_alloy

        terminal = self.sim.finished
        if terminal:
            self.agents = []
        reward = self.sim.alloy - alloy_before
        if self.shaping_gamma is not None:
            reward += self.shaping_gamma * production_potential(self.sim) - potential_before
        return (
            self._observe(),
            dict.fromkeys(AGENTS, float(reward)),
            dict.fromkeys(AGENTS, terminal),
            dict.fromkeys(AGENTS, False),
            self._infos(),
        )

    def result(self) -> Result:
        if not self.sim.finished:
            raise RuntimeError("The order has not ended")
        sim = self.sim
        return Result(
            plan=CONTINUOUS_PLAN,
            success=sim.alloy >= sim.scenario.goal,
            alloy=sim.alloy,
            recovery_alloy=self.recovery_alloy,
            facility_waits=sim.waits,
            first_backup_delivery_tick=sim.first_backup_delivery_tick,
            processor_starved_ticks=sim.processor_starved_ticks,
            processor_batch_waits=sim.processor_batch_waits,
        )
