# Counterfactual Memory Research

Adapted from [karpathy/autoresearch](https://github.com/karpathy/autoresearch).

**Research question:** Does an agent with structured counterfactual memory develop a more accurate world model faster than one with only episodic memory, and does that translate to better decisions in novel situations?

## Architecture

```
prepare.py      — Environment setup, data generation, evaluation utilities (DO NOT MODIFY)
agent_memory.py — Memory system: episodic store, counterfactual engine, world model (AGENT MODIFIES THIS)
run.py          — Runs one experiment: agent plays environment, measures performance
program.md      — Research instructions for the autonomous agent
evaluate.py     — Scoring utilities and metric computation
```

## The Environment: Contextual Resource Allocation

A game with hidden causal structure that rewards pattern recognition and counterfactual reasoning:

- N projects compete for resource allocation each round
- Each project has **hidden factors** (team quality, market timing, tech risk) that determine outcomes
- Factors **drift over time** (concept drift) — what worked last round may not work next round  
- Agent sees partial signals (noisy observations of factors) and must allocate resources
- After each round, outcomes are revealed for chosen AND unchosen allocations (natural counterfactuals)
- The agent that builds better causal models of hidden factors → better predictions → better allocations

## Metrics

- **Primary:** `decision_score` — normalized cumulative reward vs optimal oracle (0.0 = random, 1.0 = perfect)
- **Secondary:** `counterfactual_accuracy` — how well the agent predicts outcomes of paths not taken
- **Tertiary:** `adaptation_speed` — rounds to recover performance after a concept drift event

## Running

```bash
uv run prepare.py          # One-time setup: generate environments + evaluation sets
uv run run.py              # Single experiment (~5 min)
```
