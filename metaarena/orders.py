from collections import Counter
from dataclasses import asdict, replace
from functools import lru_cache
from itertools import product
from random import Random

from .experiment import Result, run_episode
from .simulation import CONTINUOUS_PLAN, PLANS, Scenario, Simulation


MAX_SEED = 2**32 - 1
LAYOUTS = {
    "play": ((10, 9), (9, 2), (10, 8), (8, 10), (3, 9), (5, 6), (2, 11), (4, 8)),
    "holdout": ((12, 9), (9, 4), (11, 10), (8, 12), (2, 9), (4, 10), (3, 12), (5, 10)),
}
INCIDENT_TICKS = (13, 16, 19, 22, 25, 28, 31, 34)
INITIAL_STOCKS = (0, 2, 4, 6, 8)


def parse_seed(value: str) -> int:
    if not value.isascii() or not value.isdecimal() or len(value) > 10:
        raise ValueError(f"Seed must be a decimal integer from 0 to {MAX_SEED}")
    seed = int(value)
    if seed > MAX_SEED:
        raise ValueError(f"Seed must be a decimal integer from 0 to {MAX_SEED}")
    return seed


@lru_cache(maxsize=640)
def calibrate(
    backup: tuple[int, int], incident_tick: int, stock: int
) -> tuple[int, str] | None:
    candidate = Scenario("candidate", "", backup, stock, incident_tick)
    original, swap = (
        run_episode(candidate, lambda sim, plan=plan: plan)[0] for plan in PLANS
    )
    final_difference = swap.alloy - original.alloy
    recovery_difference = swap.recovery_alloy - original.recovery_alloy
    # Keep orders whose early recovery and final delivery favor the same plan.
    if final_difference * recovery_difference <= 0 or max(original.alloy, swap.alloy) < 12:
        return None
    winner = "swap" if final_difference > 0 else "specialists"
    return min(original.alloy, swap.alloy) + 1, winner


def generate_order(seed: int, split: str = "play") -> Scenario:
    if not 0 <= seed <= MAX_SEED:
        raise ValueError(f"Seed must be between 0 and {MAX_SEED}")
    if split not in LAYOUTS:
        raise ValueError(f"Unknown layout split: {split}")
    rng = Random(seed)
    preferred = rng.choice(PLANS)
    candidates = list(product(LAYOUTS[split], INCIDENT_TICKS, INITIAL_STOCKS))
    rng.shuffle(candidates)
    for backup, incident_tick, stock in candidates:
        calibration = calibrate(backup, incident_tick, stock)
        if calibration is not None and calibration[1] == preferred:
            goal, _ = calibration
            label = "随机订单" if split == "play" else "保留评估订单"
            return Scenario(f"{split}-{seed}", f"{label} #{seed}", backup, stock, incident_tick,
                            goal=goal)
    raise RuntimeError(f"No feasible order in layout split {split}")


def run_batch(start: int, count: int, split: str = "play") -> dict:
    if count < 1 or start < 0 or start + count - 1 > MAX_SEED:
        raise ValueError("The batch must contain at least one seed and stay within the seed range")
    rows = []
    winners: Counter[str] = Counter()
    successes: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    starvation: Counter[str] = Counter()
    continuous_vs_rule: Counter[str] = Counter()
    conditions = set()
    policies = {
        "specialists": lambda sim: "specialists",
        "swap": lambda sim: "swap",
        "rule": Simulation.rule_plan,
        CONTINUOUS_PLAN: lambda sim: CONTINUOUS_PLAN,
    }
    for seed in range(start, start + count):
        scenario = generate_order(seed, split)
        conditions.add((scenario.backup, scenario.incident_tick, scenario.initial_stock))
        results: dict[str, Result] = {
            label: run_episode(scenario, pick)[0] for label, pick in policies.items()
        }
        winner = max(PLANS, key=lambda plan: results[plan].alloy)
        winners[winner] += 1
        for label, result in results.items():
            successes[label] += int(result.success)
            totals[label] += result.alloy
            starvation[label] += result.processor_starved_ticks
        delta = results[CONTINUOUS_PLAN].alloy - results["rule"].alloy
        continuous_vs_rule["higher" if delta > 0 else "lower" if delta < 0 else "equal"] += 1
        rows.append({
            "seed": seed, "scenario": asdict(scenario), "winning_plan": winner,
            "results": {label: asdict(result) for label, result in results.items()},
        })
    return {
        "split": split, "start_seed": start, "count": count, "unique_conditions": len(conditions),
        "wins_by_plan": {plan: winners[plan] for plan in PLANS},
        "successes": {label: successes[label] for label in policies},
        "average_alloy": {label: totals[label] / count for label in policies},
        "average_processor_starved_ticks": {label: starvation[label] / count for label in policies},
        "continuous_vs_rule_alloy": {key: continuous_vs_rule[key]
                                     for key in ("higher", "equal", "lower")},
        "orders": rows,
    }
