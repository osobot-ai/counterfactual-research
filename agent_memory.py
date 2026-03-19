"""
agent_memory.py — The memory system under research.
THIS IS THE FILE THE RESEARCH AGENT MODIFIES.

Contains three components:
1. EpisodicMemory — stores what happened (baseline)
2. CounterfactualEngine — generates and stores "what could have happened"  
3. WorldModel — internal causal model updated by both episodic and counterfactual data
4. Agent — uses all three to make allocation decisions

The research agent iterates on ALL of these: storage format, retrieval logic,
counterfactual generation strategy, world model architecture, decision policy.
"""

import random
import math
from dataclasses import dataclass, field


# ─── Episodic Memory ────────────────────────────────────────────────────────

@dataclass
class Episode:
    """A single remembered experience."""
    round_num: int
    signals: list[list[float]]      # What the agent observed
    allocation: list[float]         # What the agent did
    outcomes: list[float]           # What happened (all projects)
    reward: float                   # What the agent got
    oracle_reward: float            # Best possible reward


@dataclass 
class Counterfactual:
    """A counterfactual: what WOULD have happened with a different action."""
    round_num: int
    actual_allocation: list[float]
    alternative_allocation: list[float]
    actual_reward: float
    counterfactual_reward: float    # Computed from revealed outcomes
    regret: float                   # counterfactual_reward - actual_reward
    lesson: str                     # Natural language insight (optional)


class EpisodicMemory:
    """Stores raw experiences. Baseline memory system."""

    def __init__(self, max_size: int = 500):
        self.episodes: list[Episode] = []
        self.max_size = max_size

    def store(self, episode: Episode):
        self.episodes.append(episode)
        if len(self.episodes) > self.max_size:
            # Simple FIFO eviction — research agent can improve this
            self.episodes.pop(0)

    def recall_recent(self, n: int = 10) -> list[Episode]:
        return self.episodes[-n:]

    def recall_similar(self, signals: list[list[float]], n: int = 5) -> list[Episode]:
        """Find episodes with similar signal patterns."""
        if not self.episodes:
            return []

        def signal_distance(a: list[list[float]], b: list[list[float]]) -> float:
            total = 0
            for sa, sb in zip(a, b):
                for va, vb in zip(sa, sb):
                    total += (va - vb) ** 2
            return math.sqrt(total)

        scored = [(ep, signal_distance(ep.signals, signals)) for ep in self.episodes]
        scored.sort(key=lambda x: x[1])
        return [ep for ep, _ in scored[:n]]


# ─── Counterfactual Engine ───────────────────────────────────────────────────

class CounterfactualEngine:
    """
    Generates and stores counterfactuals.
    After each round, we know outcomes for ALL projects (not just the ones we invested in).
    This lets us compute exactly what would have happened with different allocations.
    """

    def __init__(self, max_size: int = 300):
        self.counterfactuals: list[Counterfactual] = []
        self.max_size = max_size

    def generate(self, episode: Episode, num_alternatives: int = 3) -> list[Counterfactual]:
        """
        Generate counterfactuals for a completed episode.
        Since we know all outcomes, we can compute exact counterfactual rewards.
        """
        n = len(episode.outcomes)
        budget = sum(episode.allocation)
        cfs = []

        for _ in range(num_alternatives):
            # Generate an alternative allocation
            alt = self._random_allocation(n, budget)

            # Compute what reward this allocation WOULD have gotten
            cf_reward = sum(a * o for a, o in zip(alt, episode.outcomes)) / budget

            regret = cf_reward - episode.reward
            lesson = self._extract_lesson(episode, alt, cf_reward, regret)

            cf = Counterfactual(
                round_num=episode.round_num,
                actual_allocation=episode.allocation,
                alternative_allocation=alt,
                actual_reward=episode.reward,
                counterfactual_reward=cf_reward,
                regret=regret,
                lesson=lesson,
            )
            cfs.append(cf)

        self.counterfactuals.extend(cfs)
        if len(self.counterfactuals) > self.max_size:
            self.counterfactuals = self.counterfactuals[-self.max_size:]

        return cfs

    def _random_allocation(self, n: int, budget: float) -> list[float]:
        """Generate a random valid allocation."""
        raw = [random.random() for _ in range(n)]
        total = sum(raw)
        return [r / total * budget for r in raw]

    def _extract_lesson(self, episode: Episode, alt: list[float], 
                        cf_reward: float, regret: float) -> str:
        """Extract a natural language lesson from this counterfactual."""
        if regret > 0.5:
            best_alt_idx = max(range(len(alt)), key=lambda i: alt[i])
            best_actual_idx = max(range(len(episode.allocation)), key=lambda i: episode.allocation[i])
            return f"Missed opportunity: project {best_alt_idx} was better than project {best_actual_idx}"
        elif regret < -0.3:
            return "Good decision: actual allocation outperformed this alternative"
        else:
            return "Marginal difference: allocation didn't matter much this round"

    def get_high_regret(self, threshold: float = 0.3) -> list[Counterfactual]:
        """Get counterfactuals where we significantly underperformed."""
        return [cf for cf in self.counterfactuals if cf.regret > threshold]

    def get_lessons(self) -> list[str]:
        """Get all extracted lessons."""
        return [cf.lesson for cf in self.counterfactuals if cf.lesson]


# ─── World Model ─────────────────────────────────────────────────────────────

class WorldModel:
    """
    The agent's internal causal model of how the environment works.
    Updated by both episodic memory and counterfactual analysis.
    
    Baseline: simple running averages per project.
    Research agent should evolve this toward causal structure learning.
    """

    def __init__(self, num_projects: int, num_factors: int):
        self.num_projects = num_projects
        self.num_factors = num_factors

        # Baseline: estimate factor-to-outcome weights per project
        self.signal_weights = [
            [0.0] * num_factors for _ in range(num_projects)
        ]
        self.project_baselines = [1.0] * num_projects
        self.learning_rate = 0.1
        self.update_count = 0

    def predict_outcomes(self, signals: list[list[float]]) -> list[float]:
        """Predict project outcomes from observed signals."""
        predictions = []
        for i in range(self.num_projects):
            pred = self.project_baselines[i]
            for j in range(self.num_factors):
                pred += self.signal_weights[i][j] * signals[i][j]
            predictions.append(pred)
        return predictions

    def update_from_episode(self, episode: Episode):
        """Update world model from an observed episode."""
        for i in range(self.num_projects):
            predicted = self.project_baselines[i]
            for j in range(self.num_factors):
                predicted += self.signal_weights[i][j] * episode.signals[i][j]

            error = episode.outcomes[i] - predicted

            # Gradient update on weights
            for j in range(self.num_factors):
                self.signal_weights[i][j] += self.learning_rate * error * episode.signals[i][j]
            self.project_baselines[i] += self.learning_rate * error

        self.update_count += 1

    def update_from_counterfactual(self, cf: Counterfactual, episode: Episode):
        """
        Update world model from counterfactual reasoning.
        This is the key differentiator — learning not just from what happened,
        but from reasoning about what WOULD have happened.
        
        Baseline: same as episodic update (just more data).
        Research agent should make this smarter — e.g., focus on high-regret
        counterfactuals, extract causal structure, update factor weights differently.
        """
        # For now, just reinforce the update from the same episode data
        # The research agent should improve this to extract different signal
        self.update_from_episode(episode)

    def prediction_error(self, signals: list[list[float]], outcomes: list[float]) -> float:
        """How wrong are our predictions? Lower = better world model."""
        predictions = self.predict_outcomes(signals)
        return sum((p - o) ** 2 for p, o in zip(predictions, outcomes)) / len(outcomes)

    def reset_for_drift(self):
        """Optionally reset parts of the model when drift is detected."""
        # Baseline: increase learning rate temporarily
        self.learning_rate = min(0.3, self.learning_rate * 1.5)


# ─── Agent ───────────────────────────────────────────────────────────────────

class Agent:
    """
    The decision-making agent.
    Uses episodic memory, counterfactual engine, and world model to allocate resources.
    """

    def __init__(self, num_projects: int, num_factors: int, use_counterfactuals: bool = True):
        self.episodic = EpisodicMemory()
        self.counterfactual = CounterfactualEngine()
        self.world_model = WorldModel(num_projects, num_factors)
        self.use_counterfactuals = use_counterfactuals
        self.num_projects = num_projects

        # Exploration parameters
        self.exploration_rate = 0.2    # How much to explore vs exploit
        self.min_exploration = 0.05
        self.exploration_decay = 0.995

    def decide(self, signals: list[list[float]], budget: float) -> list[float]:
        """
        Decide how to allocate budget across projects.
        Uses world model predictions + exploration.
        """
        predictions = self.world_model.predict_outcomes(signals)

        if random.random() < self.exploration_rate:
            # Explore: random allocation with bias toward predicted best
            allocation = self._soft_allocation(predictions, budget, temperature=2.0)
        else:
            # Exploit: allocate proportional to predicted value
            allocation = self._soft_allocation(predictions, budget, temperature=0.5)

        # Decay exploration
        self.exploration_rate = max(self.min_exploration, 
                                    self.exploration_rate * self.exploration_decay)

        return allocation

    def observe(self, signals, allocation, outcomes, reward, oracle_reward, round_num, drifted):
        """Process the results of a round."""
        episode = Episode(
            round_num=round_num,
            signals=signals,
            allocation=allocation,
            outcomes=outcomes,
            reward=reward,
            oracle_reward=oracle_reward,
        )

        # Store in episodic memory
        self.episodic.store(episode)

        # Update world model from experience
        self.world_model.update_from_episode(episode)

        # Generate and learn from counterfactuals (if enabled)
        if self.use_counterfactuals:
            cfs = self.counterfactual.generate(episode, num_alternatives=3)
            for cf in cfs:
                self.world_model.update_from_counterfactual(cf, episode)

        # Handle drift detection (simple: sudden performance drop)
        if drifted or (len(self.episodic.episodes) > 5 and self._detect_drift()):
            self.world_model.reset_for_drift()
            self.exploration_rate = min(0.3, self.exploration_rate * 2)

    def _soft_allocation(self, predictions: list[float], budget: float, 
                          temperature: float) -> list[float]:
        """Softmax-style allocation based on predictions."""
        # Shift predictions to avoid overflow
        max_pred = max(predictions)
        exp_preds = [math.exp((p - max_pred) / temperature) for p in predictions]
        total = sum(exp_preds)
        return [e / total * budget for e in exp_preds]

    def _detect_drift(self) -> bool:
        """Simple drift detection: recent performance much worse than historical."""
        recent = self.episodic.recall_recent(5)
        older = self.episodic.episodes[-20:-5] if len(self.episodic.episodes) > 20 else []
        if not older:
            return False
        recent_avg = sum(e.reward for e in recent) / len(recent)
        older_avg = sum(e.reward for e in older) / len(older)
        return recent_avg < older_avg * 0.7  # 30% performance drop


# ─── Experiment Interface ────────────────────────────────────────────────────

def create_agent(use_counterfactuals: bool = True) -> Agent:
    """Factory function called by run.py."""
    from prepare import NUM_PROJECTS, NUM_FACTORS
    return Agent(NUM_PROJECTS, NUM_FACTORS, use_counterfactuals=use_counterfactuals)
