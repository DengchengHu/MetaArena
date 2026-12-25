from dataclasses import asdict, dataclass
from random import Random
from time import perf_counter
from typing import Callable

from .simulation import (
    CONTINUOUS_PLAN, FACTORY, OBSERVATION_TICKS, ORE_PER_ALLOY, PLANS, PRIMARY, SCENARIOS, TEAM_PLANS,
    SIZE, WALLS, WAREHOUSE, WAREHOUSE_CAPACITY,
    Scenario, Simulation,
)


Dispatch = Callable[[Simulation], str]


@dataclass(frozen=True)
class Result:
    plan: str
    success: bool
    alloy: int
    recovery_alloy: int
    facility_waits: int
    first_backup_delivery_tick: int | None
    processor_starved_ticks: int
    processor_batch_waits: int


def run_episode(
    scenario: Scenario, pick: Dispatch, record: bool = False
) -> tuple[Result, list[dict]]:
    sim = Simulation(scenario)
    frames = [sim.snapshot()] if record else []
    incident_alloy = 0
    recovery_alloy = 0
    while not sim.finished:
        plan = None
        if sim.tick == scenario.incident_tick:
            incident_alloy = sim.alloy
            plan = pick(sim)
        sim.step(plan)
        if sim.tick == scenario.incident_tick + OBSERVATION_TICKS:
            recovery_alloy = sim.alloy - incident_alloy
        if record:
            frames.append(sim.snapshot())
    assert sim.plan is not None
    result = Result(
        sim.plan, sim.alloy >= scenario.goal, sim.alloy, recovery_alloy, sim.waits,
        sim.first_backup_delivery_tick,
        sim.processor_starved_ticks, sim.processor_batch_waits,
    )
    return result, frames


def compare(scenario: Scenario, record: bool = False) -> dict:
    episodes = {}
    for label, pick in (
        ("specialists", lambda sim: "specialists"),
        ("swap", lambda sim: "swap"),
        ("rule", Simulation.rule_plan),
        (CONTINUOUS_PLAN, lambda sim: CONTINUOUS_PLAN),
    ):
        result, frames = run_episode(scenario, pick, record)
        episodes[label] = {"result": asdict(result)}
        if record:
            episodes[label]["frames"] = frames
    board = {"size": SIZE, "walls": sorted(WALLS), "primary": PRIMARY,
             "backup": scenario.backup, "warehouse": WAREHOUSE, "factory": FACTORY}
    return {"scenario": asdict(scenario), "board": board,
            "recovery_ticks": OBSERVATION_TICKS, "episodes": episodes}


def learning_smoke_test() -> dict:
    rng = Random(42)
    values: dict[tuple, float] = {}
    visits: dict[tuple, int] = {}

    def best(sim: Simulation) -> str:
        context = sim.observe_dispatch()
        return max(PLANS, key=lambda plan: values.get((context, plan), 0.0))

    for index in range(64):
        scenario = tuple(SCENARIOS.values())[index % len(SCENARIOS)]
        selected = None

        def explore(sim: Simulation) -> str:
            nonlocal selected
            plan = rng.choice(PLANS) if rng.random() < 0.5 else best(sim)
            selected = (sim.observe_dispatch(), plan)
            return plan

        result, _ = run_episode(scenario, explore)
        assert selected is not None
        visits[selected] = visits.get(selected, 0) + 1
        prior = values.get(selected, 0.0)
        values[selected] = prior + (result.recovery_alloy - prior) / visits[selected]

    results = {name: asdict(run_episode(scenario, best)[0]) for name, scenario in SCENARIOS.items()}
    return {"seed": 42, "training_episodes": 64, "evaluation": results}


def bench(episodes: int = 200) -> dict:
    if episodes < 1:
        raise ValueError("Episode count must be positive")
    scenario = SCENARIOS["east"]
    run_episode(scenario, Simulation.rule_plan)
    start = perf_counter()
    for _ in range(episodes):
        run_episode(scenario, Simulation.rule_plan)
    seconds = perf_counter() - start
    return {"episodes": episodes, "ticks": episodes * scenario.duration, "seconds": seconds,
            "ticks_per_second": episodes * scenario.duration / seconds}


def valid_logistics(scenario: Scenario) -> bool:
    for plan in TEAM_PLANS:
        sim = Simulation(scenario)
        while not sim.finished:
            sim.step(plan if sim.tick == scenario.incident_tick else None)
            ore_accounted_for = (
                sim.stock + sum(sim.piles.values()) + sum(robot.cargo for robot in sim.robots)
                + ORE_PER_ALLOY * sim.alloy
            )
            if not 0 <= sim.stock <= WAREHOUSE_CAPACITY:
                return False
            if ore_accounted_for != sim.mined + scenario.initial_stock:
                return False
    return True


def validate() -> dict:
    scenarios = {name: compare(scenario, record=True) for name, scenario in SCENARIOS.items()}
    deterministic = all(
        item == compare(SCENARIOS[name], record=True) for name, item in scenarios.items()
    )
    comparisons = {name: {label: entry["result"] for label, entry in item["episodes"].items()}
                   for name, item in scenarios.items()}
    winners = {
        name: max(PLANS, key=lambda plan: items[plan]["recovery_alloy"])
        for name, items in comparisons.items()
    }
    learning = learning_smoke_test()
    throughput = bench()
    checks = {
        "production_chain": all(
            valid_logistics(scenario) and comparisons[name]["rule"]["success"]
            for name, scenario in SCENARIOS.items()
        ),
        "replay_is_deterministic": deterministic,
        "dispatch_has_tradeoffs": all(
            items[winners[name]]["recovery_alloy"] > items[
                next(plan for plan in PLANS if plan != winners[name])
            ]["recovery_alloy"] and items[winners[name]]["success"]
            for name, items in comparisons.items()
        ) and set(winners.values()) == set(PLANS),
        "rule_reassigns": all(comparisons[name]["rule"]["plan"] == winner
                              for name, winner in winners.items()),
        "learning_smoke": all(learning["evaluation"][name]["plan"] == winner
                              for name, winner in winners.items()),
        "headless_throughput": throughput["ticks_per_second"] >= 1000,
    }
    return {"checks": checks, "comparisons": comparisons, "learning": learning,
            "throughput": throughput, "throughput_target": 1000}
