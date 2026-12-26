"""Check the environment, train locally, or evaluate saved IPPO weights."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import torch
from pettingzoo.test import parallel_api_test

from .dispatch import GathererAction
from .experiment import Result, run_episode
from .ippo import (
    PPOConfig, RolloutCollector, load_checkpoint, make_models, policy_actions,
    save_checkpoint, update_ippo,
)
from .learning_env import ACTIONS, AGENTS, DispatchEnv
from .orders import LAYOUTS, MAX_SEED, generate_order, parse_seed
from .simulation import CONTINUOUS_PLAN, Scenario


EXPERIMENTS = {
    "A": (AGENTS, False),
    "B": (("gatherer",), False),
    "C": (("gatherer",), True),
    "D": (AGENTS, True),
}
MINE_ACTION = ACTIONS["gatherer"].index(GathererAction.MINE)


def order_signature(scenario: Scenario):
    return scenario.backup, scenario.incident_tick, scenario.initial_stock


def scenario_pool(start: int, count: int, split: str) -> list[Scenario]:
    if count < 1 or start + count - 1 > MAX_SEED:
        raise ValueError("The scenario count must be positive and stay within the order seed range")
    unique = {}
    for seed in range(start, start + count):
        scenario = generate_order(seed, split)
        unique.setdefault(order_signature(scenario), scenario)
    return list(unique.values())


def summarize(results: list[Result]) -> dict:
    if not results:
        return {"orders": 0}
    return {
        "orders": len(results),
        "success_rate": mean(result.success for result in results),
        "average_alloy": mean(result.alloy for result in results),
        "average_recovery_alloy": mean(result.recovery_alloy for result in results),
        "average_processor_starved_ticks": mean(result.processor_starved_ticks for result in results),
        "backup_delivery_rate": mean(result.first_backup_delivery_tick is not None for result in results),
    }


def rule_decision(env: DispatchEnv, _observations: dict) -> tuple[dict, float]:
    actions = env.rule_action_ids()
    return actions, float(actions["gatherer"] == MINE_ACTION)


def play_order(env: DispatchEnv, choose, seed: int):
    observations, _ = env.reset(seed=seed)
    total_reward = 0.0
    empty_mine_decisions = 0
    empty_mine_selected = 0
    empty_mine_probability_sum = 0.0
    while env.agents:
        actions, probability = choose(env, observations)
        gatherer = env.sim.robots[0]
        mine = env.sim.active_mine
        if gatherer.position == mine and gatherer.cargo == 0 and env.sim.piles[mine] == 0:
            empty_mine_decisions += 1
            empty_mine_selected += actions["gatherer"] == MINE_ACTION
            empty_mine_probability_sum += probability
        observations, rewards, _, _, _ = env.step(actions)
        total_reward += rewards[AGENTS[0]]
    result = env.result()
    delivery_tick = result.first_backup_delivery_tick
    diagnostics = {
        "empty_mine_decisions": empty_mine_decisions,
        "empty_mine_selected": empty_mine_selected,
        "empty_mine_probability_sum": empty_mine_probability_sum,
        "first_backup_delivery_delay": (
            delivery_tick - env.sim.scenario.incident_tick if delivery_tick is not None else None
        ),
    }
    return result, total_reward, diagnostics


def summarize_diagnostics(rows: list[dict]) -> dict:
    opportunities = sum(row["empty_mine_decisions"] for row in rows)
    selections = sum(row["empty_mine_selected"] for row in rows)
    probability_sum = sum(row["empty_mine_probability_sum"] for row in rows)
    deliveries = [row["first_backup_delivery_delay"] for row in rows
                  if row["first_backup_delivery_delay"] is not None]
    return {
        "empty_mine_decisions": opportunities,
        "empty_mine_harvest_rate": selections / opportunities if opportunities else None,
        "empty_mine_mean_probability": probability_sum / opportunities if opportunities else None,
        "mean_first_backup_delivery_delay": mean(deliveries) if deliveries else None,
    }


def check() -> None:
    torch.manual_seed(0)
    scenarios = [generate_order(1), generate_order(0, "holdout")]
    env = DispatchEnv(scenarios)
    parallel_api_test(env, num_cycles=128)
    for scenario in scenarios:
        env = DispatchEnv([scenario])
        result, reward, _ = play_order(env, rule_decision, seed=0)
        expected, _ = run_episode(scenario, lambda _: CONTINUOUS_PLAN)
        if result != expected or reward != expected.alloy - env.initial_alloy:
            raise RuntimeError(f"Dispatch environment differs from the simulator on {scenario.name}")

    environments = [DispatchEnv(scenarios), DispatchEnv(scenarios)]
    collector = RolloutCollector(environments, seed=0)
    rollout = collector.collect(make_models(), timesteps=128)
    if not rollout.episodes or not torch.isfinite(rollout.rewards).all():
        raise RuntimeError("Untrained policy did not produce a valid complete order")
    print("Environment, rule replay, reward accounting and untrained rollout passed.")


def train(args) -> None:
    if min(args.steps, args.envs, args.rollout) < 1 or args.steps % args.envs:
        raise ValueError("--steps and --rollout must be positive; --steps must be a multiple of --envs")
    if args.checkpoint_every < 1 or args.checkpoint_every % args.envs:
        raise ValueError("--checkpoint-every must be positive and a multiple of --envs")
    pool = scenario_pool(args.start_seed, args.count, "play")
    policy_roles, shaping = EXPERIMENTS[args.experiment]
    run_name = f"seed-{args.seed}"
    if args.experiment != "A":
        run_name = f"experiment-{args.experiment}-{run_name}"
    output = args.output or Path("artifacts/ippo") / run_name
    if output.exists():
        raise ValueError(f"Run directory already exists: {output}. Pick a fresh --output path.")
    output.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(args.seed)
    config = PPOConfig()
    models = make_models()
    optimizers = {
        agent: torch.optim.Adam(models[agent].parameters(), lr=config.learning_rate, eps=1e-5)
        for agent in policy_roles
    }
    shaping_gamma = config.gamma if shaping else None
    collector = RolloutCollector(
        [DispatchEnv(pool, shaping_gamma=shaping_gamma) for _ in range(args.envs)],
        args.seed, policy_roles,
    )
    metadata = {
        "experiment": args.experiment,
        "seed": args.seed,
        "policy_roles": list(policy_roles),
        "reward": "potential" if shaping else "alloy",
        "training_scenarios": [asdict(scenario) for scenario in pool],
        "ppo": asdict(config),
        "envs": args.envs,
        "rollout": args.rollout,
        "checkpoint_every": args.checkpoint_every,
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    snapshots = output / "snapshots"
    snapshots.mkdir()
    save_checkpoint(snapshots / "step-000000.pt", models, {**metadata, "steps": 0})
    steps = 0
    next_snapshot = args.checkpoint_every
    with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
        while steps < args.steps:
            boundary = min(next_snapshot, args.steps)
            horizon = min(args.rollout, (boundary - steps) // args.envs)
            started = perf_counter()
            rollout = collector.collect(models, horizon)
            sampled = perf_counter()
            updates = update_ippo(models, optimizers, rollout, config)
            steps += horizon * args.envs
            row = {
                "steps": steps,
                "sampling_seconds": round(sampled - started, 4),
                "update_seconds": round(perf_counter() - sampled, 4),
                "rollout": summarize(rollout.episodes),
                "roles": updates,
            }
            checkpoint_metadata = {**metadata, "steps": steps}
            save_checkpoint(output / "checkpoint.pt", models, checkpoint_metadata)
            if steps == boundary:
                save_checkpoint(snapshots / f"step-{steps:06d}.pt", models, checkpoint_metadata)
                next_snapshot += args.checkpoint_every
            line = json.dumps(row)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
    print(f"Checkpoint: {output / 'checkpoint.pt'}")


def evaluate(args) -> None:
    if min(args.random_repeats, args.sample_repeats) < 1:
        raise ValueError("--random-repeats and --sample-repeats must be positive")
    input_paths = (args.checkpoint, *args.exclude_report)
    if args.report and any(args.report.resolve() == path.resolve() for path in input_paths):
        raise ValueError("The report path must differ from the checkpoint and excluded reports")
    models, metadata = load_checkpoint(args.checkpoint)
    candidates = scenario_pool(args.start_seed, args.count, args.split)
    excluded_scenarios = list(metadata["training_scenarios"])
    for path in args.exclude_report:
        previous = json.loads(path.read_text(encoding="utf-8"))
        excluded_scenarios.extend(row["scenario"] for row in previous["orders"])
    excluded = {
        (tuple(scenario["backup"]), scenario["incident_tick"], scenario["initial_stock"])
        for scenario in excluded_scenarios
    }
    pool = [scenario for scenario in candidates if order_signature(scenario) not in excluded]
    if not pool:
        raise ValueError("No unused evaluation configurations remain in the specified seed range")
    policy_roles = tuple(metadata.get("policy_roles", AGENTS))
    rng = Random(args.seed)
    generator = torch.Generator().manual_seed(args.seed)

    def random_decision(_env, observations):
        legal = {agent: observations[agent]["action_mask"].nonzero()[0].tolist()
                 for agent in AGENTS}
        actions = {agent: rng.choice(indices) for agent, indices in legal.items()}
        gatherer = legal["gatherer"]
        return actions, float(MINE_ACTION in gatherer) / len(gatherer)

    def learned_decision(env, observations, sample=None):
        rule = {} if policy_roles == AGENTS else env.rule_action_ids()
        return policy_actions(models, observations, policy_roles, rule, generator=sample)

    policies = (
        ("ippo", learned_decision, 1),
        ("ippo_sample", lambda env, obs: learned_decision(env, obs, generator), args.sample_repeats),
        ("rule", rule_decision, 1),
        ("random", random_decision, args.random_repeats),
    )
    rows = []
    summaries = {name: [] for name, _, _ in policies}
    diagnostic_rows = {name: [] for name, _, _ in policies}
    for scenario in pool:
        env = DispatchEnv([scenario])
        results = {}
        diagnostics = {}
        for name, policy, repeats in policies:
            played = [play_order(env, policy, seed=args.seed) for _ in range(repeats)]
            episodes = [result for result, _, _ in played]
            detail = [row for _, _, row in played]
            summaries[name].extend(episodes)
            diagnostic_rows[name].extend(detail)
            results[name] = [asdict(episode) for episode in episodes]
            diagnostics[name] = detail
        rows.append({"scenario": asdict(scenario), "policies": results, "diagnostics": diagnostics})
    summary = {
        "split": args.split, "start_seed": args.start_seed, "requested_seeds": args.count,
        "unique_conditions": len(pool), "checkpoint_steps": metadata["steps"],
        "excluded_conditions": len(candidates) - len(pool), "experiment": metadata.get("experiment", "A"),
        "policy_roles": list(policy_roles),
        "policies": {name: {**summarize(results), **summarize_diagnostics(diagnostic_rows[name])}
                     for name, results in summaries.items()},
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps({**summary, "orders": rows}, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        summary["report"] = str(args.report)
    print(json.dumps(summary, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="MetaArena Independent PPO")
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("check", help="check the environment and sample with an untrained model")

    training = modes.add_parser("train", help="train a dispatch experiment on CPU")
    training.add_argument("--experiment", type=str.upper, choices=EXPERIMENTS, default="A")
    training.add_argument("--steps", type=int, default=20_000)
    training.add_argument("--checkpoint-every", type=int, default=20_000)
    training.add_argument("--envs", type=int, default=8)
    training.add_argument("--rollout", type=int, default=256)
    training.add_argument("--seed", type=parse_seed, default=42)
    training.add_argument("--start-seed", type=parse_seed, default=0)
    training.add_argument("--count", type=int, default=8, help="number of candidate play seeds")
    training.add_argument("--output", type=Path, help="fresh directory for checkpoints and metrics")

    evaluation = modes.add_parser("evaluate", help="compare a checkpoint with rule and random dispatch")
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--split", choices=LAYOUTS, default="holdout")
    evaluation.add_argument("--start-seed", type=parse_seed, default=0)
    evaluation.add_argument("--count", type=int, default=32)
    evaluation.add_argument("--seed", type=parse_seed, default=42)
    evaluation.add_argument("--random-repeats", type=int, default=5)
    evaluation.add_argument("--sample-repeats", type=int, default=5)
    evaluation.add_argument("--exclude-report", type=Path, action="append", default=[],
                            help="exclude configurations recorded in a previous evaluation report")
    evaluation.add_argument("--report", type=Path)

    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        if args.mode == "check":
            check()
        elif args.mode == "train":
            train(args)
        else:
            evaluate(args)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
