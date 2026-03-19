# Counterfactual Memory Autoresearch

This is an autonomous research experiment investigating whether **structured counterfactual memory** helps agents develop better **world models** faster than episodic memory alone.

Adapted from [karpathy/autoresearch](https://github.com/karpathy/autoresearch). Same loop, different domain: instead of optimizing LLM training, you're optimizing memory architecture.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar19`). The branch `autoresearch/<tag>` must not already exist — this is a fresh run.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context and environment design.
   - `prepare.py` — fixed constants, environment, evaluation utilities. Do not modify.
   - `run.py` — experiment runner that compares counterfactual vs episodic-only agents. Do not modify.
   - `agent_memory.py` — the file you modify. Memory architecture, counterfactual engine, world model, decision policy.
4. **Verify data exists**: Check that `data/eval_seeds.json` exists. If not, run `python3 prepare.py`.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## The Environment

A contextual resource allocation game with hidden causal structure:
- 6 projects, each with 4 hidden causal factors determining outcomes
- Agent sees noisy signals each round, allocates budget across projects
- After each round, outcomes for ALL projects are revealed (natural counterfactual data)
- Every 40 rounds, hidden factors shift (concept drift)
- 200 rounds per episode, 20 evaluation episodes

The key insight: because all outcomes are revealed, the agent gets *free counterfactual data* every round. The question is whether the memory system can USE that data effectively.

## Experimentation

Each experiment runs on CPU (no GPU needed). The evaluation runs through 20 fixed episodes comparing two agents:
- **Counterfactual agent**: `use_counterfactuals=True` — uses episodic memory + counterfactual engine + world model
- **Episodic-only agent**: `use_counterfactuals=False` — uses episodic memory + world model only

Both agents use the same `agent_memory.py`. The only difference is whether counterfactual generation and learning is enabled.

Run an experiment: `python3 run.py > run.log 2>&1`

**What you CAN do:**
- Modify `agent_memory.py` — this is the only file you edit. Everything is fair game: memory storage, retrieval, eviction, counterfactual generation, counterfactual learning, world model architecture, decision policy, exploration strategy.

**What you CANNOT do:**
- Modify `prepare.py`. It is read-only. It contains the fixed environment and evaluation.
- Modify `run.py`. It is read-only. It contains the experiment comparison harness.
- Install new packages. Only Python standard library is available.

**The goal is simple: maximize `improvement_pct`** — how much better the counterfactual agent performs vs episodic-only. Since both agents share the same code and only differ by `use_counterfactuals`, any improvement must come from making counterfactual memory genuinely useful.

**Key constraint:** Changes to `agent_memory.py` affect BOTH agents (episodic memory, world model, and decision policy are shared). The counterfactual agent gets the *additional* benefit of the `CounterfactualEngine` and `update_from_counterfactual()`. So your changes need to make the counterfactual pathway add value beyond what episodic learning alone provides.

## What to Improve (Research Surface)

The baseline `agent_memory.py` is intentionally naive. Here's where to focus:

### High Priority — `update_from_counterfactual()` 
Currently identical to `update_from_episode()` — this is the biggest opportunity. Ideas:
- Weight updates by regret magnitude (high-regret counterfactuals are more informative)
- Extract causal rules: "when signal[i] > threshold, project i outperforms"
- Focus learning on the DIFFERENCE between actual and counterfactual outcomes
- Use counterfactuals to identify which factors actually predict outcomes vs noise
- Separate learning rates for counterfactual vs episodic updates

### Medium Priority — Counterfactual Generation
Currently generates random alternatives. Better strategies:
- Strategic alternatives: "what if I'd gone all-in on the best-signaled project?"
- Opposite allocations: "what if I'd done the inverse of what I chose?"
- Targeted exploration: generate alternatives that test specific hypotheses about factor importance

### Medium Priority — World Model
Currently simple linear weights. Ideas:
- Factor interaction terms (factor[i] * factor[j])
- Nonlinear transformations of signals
- Separate "counterfactual-informed" weights vs "episodic" weights
- Bayesian-style uncertainty tracking per factor
- Drift detection that uses counterfactual prediction errors as an early signal

### Lower Priority — Memory & Decision
- Importance-weighted memory eviction (not FIFO)
- Counterfactual-guided exploration (explore where regret was highest)
- Memory consolidation (compress old episodes into rules)

## Output format

When the script finishes it prints a summary like:

```
---
cf_decision_score: 0.822800
ep_decision_score: 0.821200
improvement_pct:   0.2000
cf_adaptation:     41.30
ep_adaptation:     41.20
episodes_run:      20
elapsed_seconds:   25.3
```

Extract the key metric from the log:

```
grep "^improvement_pct:" run.log
```

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated, NOT comma-separated).

The TSV has a header row and 5 columns:

```
commit	improvement_pct	cf_score	status	description
```

1. git commit hash (short, 7 chars)
2. improvement_pct achieved (e.g. 0.20) — use 0.00 for crashes
3. cf_decision_score (e.g. 0.8228) — use 0.00 for crashes
4. status: `keep`, `discard`, or `crash`
5. short text description of what this experiment tried

Example:

```
commit	improvement_pct	cf_score	status	description
a1b2c3d	0.20	0.8228	keep	baseline
b2c3d4e	3.50	0.8315	keep	weight counterfactual updates by regret
c3d4e5f	-1.20	0.8180	discard	double learning rate for counterfactuals
d4e5f6g	0.00	0.00	crash	added numpy dependency (not available)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar19`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on
2. Tune `agent_memory.py` with an experimental idea by directly hacking the code.
3. git commit
4. Run the experiment: `python3 run.py > run.log 2>&1` (redirect everything — do NOT use tee or let output flood your context)
5. Read out the results: `grep "^improvement_pct:\|^cf_decision_score:" run.log`
6. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to read the Python stack trace and attempt a fix. If you can't get things to work after more than a few attempts, give up on that idea.
7. Record the results in the tsv (NOTE: do not commit the results.tsv file, leave it untracked by git)
8. If improvement_pct improved (higher), you "advance" the branch, keeping the git commit
9. If improvement_pct is equal or worse, you git reset back to where you started

The idea is that you are a completely autonomous researcher trying things out. If they work, keep. If they don't, discard. And you're advancing the branch so that you can iterate.

**Timeout**: Each experiment should take ~30 seconds. If a run exceeds 2 minutes, kill it and treat it as a failure.

**Crashes**: If a run crashes (bug, import error, etc.), use your judgment: typo → fix and re-run. Fundamentally broken idea → skip it, log "crash", move on.

**NEVER STOP**: Once the experiment loop has begun (after the initial setup), do NOT pause to ask the human if you should continue. Do NOT ask "should I keep going?" or "is this a good stopping point?". The human might be asleep, or gone from a computer and expects you to continue working *indefinitely* until you are manually stopped. You are autonomous. If you run out of ideas, think harder — re-read the in-scope files for new angles, try combining previous near-misses, try more radical architectural changes. The loop runs until the human interrupts you, period.

## Metrics to Beat

- **Baseline**: ~0.2% improvement (naive counterfactual = same as episodic update)
- **Target**: >5% improvement
- **Stretch**: >15% improvement
- **Moonshot**: >25% improvement with faster adaptation speed

## Remember

You are researching a genuine open question: what makes counterfactual memory useful? The changes you discover that improve the metric ARE the research findings. Document your reasoning in commit messages and the description column.
