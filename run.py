"""
run.py — Runs a single experiment.
Evaluates the current agent_memory.py against the evaluation set.

Flow:
1. Create two agents: one WITH counterfactual memory, one WITHOUT (episodic only)
2. Run both through the same environments
3. Compare metrics
4. Save results with a hash of the current agent_memory.py code

Each experiment takes ~5 minutes (configurable via TIME_BUDGET_SECONDS).
"""

import json
import time
import hashlib
from pathlib import Path
from datetime import datetime

from prepare import (
    Environment, compute_metrics, generate_eval_seeds,
    NUM_ROUNDS, RESULTS_DIR, DATA_DIR, BUDGET
)
from agent_memory import create_agent

TIME_BUDGET_SECONDS = 300  # 5 minutes


def code_hash() -> str:
    """Hash of agent_memory.py — identifies this version."""
    code = Path("agent_memory.py").read_text()
    return hashlib.sha256(code.encode()).hexdigest()[:12]


def run_episode(agent, seed: int) -> dict:
    """Run one agent through one episode, return metrics."""
    env = Environment.create(seed)

    for _ in range(NUM_ROUNDS):
        signals = env.get_signals()
        allocation = agent.decide(signals, BUDGET)
        result = env.step(allocation)
        agent.observe(
            signals=result["signals"],
            allocation=result["allocation"],
            outcomes=result["outcomes"],
            reward=result["reward"],
            oracle_reward=result["oracle_reward"],
            round_num=result["round"],
            drifted=result["drifted"],
        )

    return compute_metrics(env.history)


def run_experiment():
    """Main experiment: compare counterfactual vs episodic-only agents."""
    start_time = time.time()
    version = code_hash()

    print(f"🧪 Experiment started — agent_memory.py version: {version}")
    print(f"⏱️  Time budget: {TIME_BUDGET_SECONDS}s")
    print()

    # Load eval seeds
    seeds_file = DATA_DIR / "eval_seeds.json"
    if not seeds_file.exists():
        print("❌ Run prepare.py first!")
        return
    seeds = json.loads(seeds_file.read_text())

    results = {
        "version": version,
        "timestamp": datetime.now().isoformat(),
        "counterfactual": [],
        "episodic_only": [],
    }

    episodes_run = 0
    for i, seed in enumerate(seeds):
        elapsed = time.time() - start_time
        if elapsed > TIME_BUDGET_SECONDS:
            print(f"⏱️  Time budget reached after {episodes_run} episodes")
            break

        # Run counterfactual agent
        cf_agent = create_agent(use_counterfactuals=True)
        cf_metrics = run_episode(cf_agent, seed)
        results["counterfactual"].append(cf_metrics)

        # Run episodic-only agent (same environment)
        ep_agent = create_agent(use_counterfactuals=False)
        ep_metrics = run_episode(ep_agent, seed)
        results["episodic_only"].append(ep_metrics)

        episodes_run += 1
        print(f"  Episode {i+1}/{len(seeds)}: "
              f"CF={cf_metrics['decision_score']:.4f} vs "
              f"EP={ep_metrics['decision_score']:.4f} "
              f"({'✅ CF wins' if cf_metrics['decision_score'] > ep_metrics['decision_score'] else '❌ EP wins'})")

    # Aggregate results
    def avg(lst, key):
        return sum(d[key] for d in lst) / len(lst) if lst else 0

    cf_score = avg(results["counterfactual"], "decision_score")
    ep_score = avg(results["episodic_only"], "decision_score")
    cf_adapt = avg(results["counterfactual"], "adaptation_speed")
    ep_adapt = avg(results["episodic_only"], "adaptation_speed")

    improvement = ((cf_score - ep_score) / ep_score * 100) if ep_score > 0 else 0

    summary = {
        "version": version,
        "episodes_run": episodes_run,
        "elapsed_seconds": round(time.time() - start_time, 1),
        "cf_decision_score": round(cf_score, 4),
        "ep_decision_score": round(ep_score, 4),
        "improvement_pct": round(improvement, 2),
        "cf_adaptation_speed": round(cf_adapt, 2),
        "ep_adaptation_speed": round(ep_adapt, 2),
        "cf_wins": improvement > 0,
    }

    print()
    print("=" * 60)
    print(f"📊 RESULTS — version {version}")
    print(f"   Counterfactual agent:  {cf_score:.4f} decision score, {cf_adapt:.1f} rounds to adapt")
    print(f"   Episodic-only agent:   {ep_score:.4f} decision score, {ep_adapt:.1f} rounds to adapt")
    print(f"   Improvement:           {improvement:+.2f}%")
    print(f"   Winner:                {'🧠 Counterfactual' if improvement > 0 else '📝 Episodic'}")
    print("=" * 60)

    # Save results
    result_file = RESULTS_DIR / f"experiment_{version}_{int(time.time())}.json"
    result_file.write_text(json.dumps({"summary": summary, "raw": results}, indent=2))
    print(f"\n💾 Results saved to {result_file}")

    # Append to leaderboard
    leaderboard_file = RESULTS_DIR / "leaderboard.jsonl"
    with open(leaderboard_file, "a") as f:
        f.write(json.dumps(summary) + "\n")
    print(f"📋 Appended to {leaderboard_file}")

    # Print grep-friendly summary (autoresearch compatible format)
    print("\n---")
    print(f"cf_decision_score: {cf_score:.6f}")
    print(f"ep_decision_score: {ep_score:.6f}")
    print(f"improvement_pct:   {improvement:.4f}")
    print(f"cf_adaptation:     {cf_adapt:.2f}")
    print(f"ep_adaptation:     {ep_adapt:.2f}")
    print(f"episodes_run:      {episodes_run}")
    print(f"elapsed_seconds:   {time.time() - start_time:.1f}")

    return summary


if __name__ == "__main__":
    run_experiment()
