"""
prepare.py — Environment setup, data generation, evaluation utilities.
DO NOT MODIFY. This is the fixed infrastructure the research agent builds on.

The environment is a Contextual Resource Allocation game:
- Each round: agent sees noisy signals about N projects, allocates budget across them
- Each project has hidden causal factors that determine its outcome
- Factors drift over time (concept drift), forcing the agent to continuously update its world model
- After each round, outcomes for ALL projects are revealed (enabling counterfactual learning)
"""

import json
import os
import random
import hashlib
import math
from dataclasses import dataclass, field, asdict
from typing import Optional
from pathlib import Path

# ─── Constants ───────────────────────────────────────────────────────────────

NUM_PROJECTS = 6           # Number of projects to allocate across
NUM_FACTORS = 4            # Hidden causal factors per project
BUDGET = 100               # Total budget per round
NUM_ROUNDS = 200           # Rounds per episode
DRIFT_INTERVAL = 40        # Rounds between concept drift events
SIGNAL_NOISE = 0.3         # Noise in observed signals (0 = perfect info, 1 = pure noise)
NUM_EVAL_EPISODES = 20     # Evaluation episodes for scoring
SEED = 42

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")


# ─── Environment ─────────────────────────────────────────────────────────────

@dataclass
class ProjectState:
    """Hidden state of a single project."""
    factors: list[float]          # Hidden causal factors (each in [-1, 1])
    factor_weights: list[float]   # How much each factor contributes to outcome
    base_return: float            # Base expected return

    def true_value(self) -> float:
        """Compute true expected value from hidden factors."""
        weighted = sum(f * w for f, w in zip(self.factors, self.factor_weights))
        return self.base_return + weighted

    def noisy_signal(self, rng: random.Random) -> list[float]:
        """Observable (noisy) signals the agent can see."""
        return [
            f + rng.gauss(0, SIGNAL_NOISE) for f in self.factors
        ]


@dataclass
class Environment:
    """The full game environment."""
    projects: list[ProjectState]
    round_num: int = 0
    rng: random.Random = field(default_factory=lambda: random.Random(SEED))
    history: list[dict] = field(default_factory=list)

    @classmethod
    def create(cls, seed: int) -> "Environment":
        rng = random.Random(seed)
        projects = []
        for _ in range(NUM_PROJECTS):
            factors = [rng.uniform(-1, 1) for _ in range(NUM_FACTORS)]
            weights = [rng.uniform(0.5, 2.0) for _ in range(NUM_FACTORS)]
            base = rng.uniform(0.5, 1.5)
            projects.append(ProjectState(factors, weights, base))
        return cls(projects=projects, rng=rng)

    def get_signals(self) -> list[list[float]]:
        """Get noisy signals for all projects (what the agent sees)."""
        return [p.noisy_signal(self.rng) for p in self.projects]

    def get_true_values(self) -> list[float]:
        """Get true values for all projects (revealed after allocation)."""
        return [p.true_value() for p in self.projects]

    def apply_drift(self):
        """Concept drift: shift hidden factors."""
        for p in self.projects:
            drift_idx = self.rng.randint(0, NUM_FACTORS - 1)
            p.factors[drift_idx] = self.rng.uniform(-1, 1)
            # Occasionally swap factor weights too
            if self.rng.random() < 0.3:
                i, j = self.rng.sample(range(NUM_FACTORS), 2)
                p.factor_weights[i], p.factor_weights[j] = p.factor_weights[j], p.factor_weights[i]

    def step(self, allocation: list[float]) -> dict:
        """
        Execute one round.
        Args:
            allocation: list of floats summing to BUDGET (how much to put in each project)
        Returns:
            dict with signals, allocation, outcomes (for ALL projects), reward, oracle_reward
        """
        assert len(allocation) == NUM_PROJECTS
        assert abs(sum(allocation) - BUDGET) < 1.0, f"Allocation must sum to {BUDGET}, got {sum(allocation)}"

        signals = self.get_signals()
        true_values = self.get_true_values()

        # Reward = sum of (allocation_fraction * project_outcome) for each project
        # Project outcome includes noise to simulate real-world variance
        outcomes = []
        for i, tv in enumerate(true_values):
            noise = self.rng.gauss(0, 0.2)
            outcomes.append(tv + noise)

        reward = sum(a * o for a, o in zip(allocation, outcomes)) / BUDGET

        # Oracle: what's the best possible allocation? (all budget on highest-value project)
        best_idx = max(range(NUM_PROJECTS), key=lambda i: outcomes[i])
        oracle_reward = outcomes[best_idx]

        # Concept drift check
        self.round_num += 1
        drifted = False
        if self.round_num % DRIFT_INTERVAL == 0:
            self.apply_drift()
            drifted = True

        result = {
            "round": self.round_num,
            "signals": signals,
            "allocation": allocation,
            "outcomes": outcomes,          # ALL outcomes revealed (counterfactual data!)
            "reward": reward,
            "oracle_reward": oracle_reward,
            "normalized_score": reward / oracle_reward if oracle_reward > 0 else 0,
            "drifted": drifted,
        }

        self.history.append(result)
        return result


# ─── Evaluation ──────────────────────────────────────────────────────────────

def compute_metrics(history: list[dict]) -> dict:
    """Compute all metrics from a completed episode history."""
    if not history:
        return {"decision_score": 0, "counterfactual_accuracy": 0, "adaptation_speed": 0}

    # Decision score: average normalized score across all rounds
    decision_score = sum(r["normalized_score"] for r in history) / len(history)

    # Adaptation speed: average rounds to recover >0.7 normalized score after drift
    drift_rounds = [r["round"] for r in history if r["drifted"]]
    recovery_times = []
    for dr in drift_rounds:
        post_drift = [r for r in history if r["round"] > dr]
        for i, r in enumerate(post_drift):
            if r["normalized_score"] > 0.7:
                recovery_times.append(i + 1)
                break
        else:
            recovery_times.append(len(post_drift) if post_drift else NUM_ROUNDS)

    adaptation_speed = sum(recovery_times) / len(recovery_times) if recovery_times else 0

    return {
        "decision_score": round(decision_score, 4),
        "adaptation_speed": round(adaptation_speed, 2),
        "num_rounds": len(history),
        "num_drifts": len(drift_rounds),
        "total_reward": round(sum(r["reward"] for r in history), 4),
        "total_oracle_reward": round(sum(r["oracle_reward"] for r in history), 4),
    }


def generate_eval_seeds() -> list[int]:
    """Generate deterministic evaluation seeds."""
    rng = random.Random(SEED + 1000)
    return [rng.randint(0, 2**31) for _ in range(NUM_EVAL_EPISODES)]


# ─── Data Prep ───────────────────────────────────────────────────────────────

def prepare():
    """One-time setup: generate eval seeds, create directories."""
    DATA_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    seeds = generate_eval_seeds()
    with open(DATA_DIR / "eval_seeds.json", "w") as f:
        json.dump(seeds, f)

    print(f"✅ Generated {len(seeds)} evaluation seeds")
    print(f"✅ Data dir: {DATA_DIR}")
    print(f"✅ Results dir: {RESULTS_DIR}")
    print(f"\nEnvironment config:")
    print(f"  Projects: {NUM_PROJECTS}")
    print(f"  Hidden factors per project: {NUM_FACTORS}")
    print(f"  Rounds per episode: {NUM_ROUNDS}")
    print(f"  Concept drift every: {DRIFT_INTERVAL} rounds")
    print(f"  Signal noise: {SIGNAL_NOISE}")
    print(f"  Budget per round: {BUDGET}")


if __name__ == "__main__":
    prepare()
