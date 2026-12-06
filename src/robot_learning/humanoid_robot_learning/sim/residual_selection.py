"""Paired rollout comparisons for residual PPO checkpoint selection."""

import math


MAX_SUCCESS_MOTION_COST = 0.25
TRAVEL_METRICS = ("wrist_travel_cm", "joint_travel_rad")
BENCHMARK_MIN_SUCCESS_RATE = 0.20
BENCHMARK_DEVELOPMENT_TRIALS = 24
BENCHMARK_EVALUATION_TRIALS = 40


def success_motion_cost(weighted_travel: float) -> float:
    """Keep the linear deduction at low travel and soften the transition to the cap."""
    linear_limit = 0.8 * MAX_SUCCESS_MOTION_COST
    if weighted_travel <= linear_limit:
        return weighted_travel
    headroom = MAX_SUCCESS_MOTION_COST - linear_limit
    return MAX_SUCCESS_MOTION_COST - headroom / (1 + (weighted_travel - linear_limit) / headroom)


def compare_trials(reference, candidate):
    """Compare success per seed and travel only on seeds both policies solved."""
    gains, regressions = [], []
    shared = []
    for before, after in zip(reference["trials"], candidate["trials"], strict=True):
        if before["seed"] != after["seed"]:
            raise ValueError("Policy comparisons require matching layout seeds in the same order.")
        if before["success"] and after["success"]:
            shared.append((before, after))
        elif before["success"]:
            regressions.append(before["seed"])
        elif after["success"]:
            gains.append(after["seed"])
    travel = {
        metric: {label: math.fsum(pair[i][metric] for pair in shared) / len(shared)
                 for i, label in enumerate(("reference", "candidate"))}
        for metric in TRAVEL_METRICS
    } if shared else None
    return {"gains": gains, "regressions": regressions, "shared_successes": len(shared), "mean_travel": travel}


def passes_gate(comparison, *, select_for_motion: bool):
    """Require all reference successes and, when measurable, a travel improvement."""
    if comparison["regressions"]:
        return False
    travel = comparison["mean_travel"]
    if travel is None:
        return bool(comparison["gains"])
    if not select_for_motion:
        return True
    return (all(row["candidate"] <= row["reference"] for row in travel.values())
            and any(row["candidate"] < row["reference"] for row in travel.values()))


def benchmark_result(reference, candidate):
    """Apply the success floor and strict paired travel criteria to a benchmark suite."""
    if not reference["trials"]:
        raise ValueError("The benchmark requires at least one paired trial.")
    comparison = compare_trials(reference, candidate)
    accuracy = {
        label: sum(row["success"] for row in result["trials"]) / len(result["trials"])
        for label, result in (("normal", reference), ("reduced", candidate))
    }
    travel = comparison["mean_travel"]
    passed = (min(accuracy.values()) >= BENCHMARK_MIN_SUCCESS_RATE
              and travel is not None and passes_gate(comparison, select_for_motion=True))
    return {**comparison, "accuracy": accuracy, "passed": passed}


def benchmark_motion_key(comparison):
    """Rank eligible policies by mean relative wrist and joint travel on normal-policy successes."""
    return math.fsum(
        row["candidate"] / row["reference"] if row["reference"] > 0 else 1.0
        for row in comparison["mean_travel"].values()
    )


def prefer_checkpoint(candidate, incumbent, *, optimize_motion: bool):
    """Favor success count and optionally break ties by travel on shared successes."""
    if candidate["successes"] != incumbent["successes"]:
        return candidate["successes"] > incumbent["successes"]
    if not optimize_motion:
        return False

    candidate_trials = {row["seed"]: row for row in candidate["trials"] if row["success"]}
    incumbent_trials = {row["seed"]: row for row in incumbent["trials"] if row["success"]}
    shared_seeds = sorted(candidate_trials.keys() & incumbent_trials.keys())
    if not shared_seeds:
        return False

    def travel(trials):
        return tuple(math.fsum(trials[seed][metric] for seed in shared_seeds)
                     for metric in TRAVEL_METRICS)

    return travel(candidate_trials) < travel(incumbent_trials)
