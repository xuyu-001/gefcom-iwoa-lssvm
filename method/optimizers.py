from __future__ import annotations

import math

from dataclasses import dataclass

from typing import Callable

import numpy as np

@dataclass(slots=True)
class OptimizationResult:
    best_position: np.ndarray
    best_score: float
    convergence: list[float]
    evaluations: int
    stop_reason: str
    archive_positions: np.ndarray | None = None
    archive_scores: np.ndarray | None = None

Objective = Callable[[np.ndarray], float]

def _clip(position: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.clip(position, lower, upper)

def _tent_sequence(n_rows: int, n_cols: int, rng: np.random.Generator) -> np.ndarray:
    sequence = np.empty((n_rows, n_cols), dtype=float)
    for col in range(n_cols):
        value = float(rng.uniform(0.01, 0.99))
        if abs(value - 0.5) < 1e-6:
            value = 0.37
        for row in range(n_rows):
            sequence[row, col] = value
            value = 2.0 * value if value < 0.5 else 2.0 * (1.0 - value)
            if value <= 1e-12 or value >= 1.0 - 1e-12:
                value = float(rng.uniform(0.01, 0.99))
    return sequence

def _check_bounds(lower: np.ndarray, upper: np.ndarray, dim: int) -> None:
    if lower.shape != (dim,) or upper.shape != (dim,):
        raise ValueError("Bounds must have shape (dim,)")
    if np.any(lower >= upper):
        raise ValueError("Every lower bound must be smaller than its upper bound")

def _levy_step(dim: int, rng: np.random.Generator, beta: float = 1.5) -> np.ndarray:
    """Sample a bounded symmetric Levy-like step for population diversification."""
    sigma_u = (
        math.gamma(1.0 + beta)
        * np.sin(np.pi * beta / 2.0)
        / (
            math.gamma((1.0 + beta) / 2.0)
            * beta
            * (2.0 ** ((beta - 1.0) / 2.0))
        )
    ) ** (1.0 / beta)
    u = rng.normal(0.0, sigma_u, size=dim)
    v = rng.normal(0.0, 1.0, size=dim)
    step = u / (np.abs(v) ** (1.0 / beta))
    return np.clip(step, -8.0, 8.0)

def whale_optimize_hybrid(
    objective: Objective,
    lower,
    upper,
    *,
    population: int = 30,
    iterations: int = 80,
    seed: int = 1,
    patience: int = 0,
    levy_fraction: float = 0.2,
    annealing_rate: float = 0.85,
) -> OptimizationResult:
    """Multi-strategy WOA inspired by EWOA, MHWOA, and LSWOA.

    Components:
    - Tent-map initialization followed by opposition-based selection.
    - Nonlinear convergence factor and adaptive inertia on the encircling phase.
    - Iteration-dependent spiral scope.
    - Simulated-annealing acceptance of uphill proposals.
    - Stagnation-triggered Levy perturbation of the worst individuals.
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    dim = lower.size
    _check_bounds(lower, upper, dim)
    if population < 6 or iterations < 1:
        raise ValueError("population must be >= 6 and iterations >= 1")
    rng = np.random.default_rng(seed)
    span = upper - lower

    tent = lower + _tent_sequence(population, dim, rng) * span
    opposite = _clip(lower + upper - tent, lower, upper)
    candidates = np.vstack([tent, opposite])
    candidate_scores = np.array([float(objective(p)) for p in candidates])
    evaluations = candidates.shape[0]
    chosen = np.argsort(candidate_scores)[:population]
    positions = candidates[chosen].copy()
    scores = candidate_scores[chosen].copy()
    best_idx = int(np.argmin(scores))
    best = positions[best_idx].copy()
    best_score = float(scores[best_idx])

    convergence: list[float] = []
    stale = 0
    stop_reason = "max_iterations"
    use_uphill_acceptance = annealing_rate > 0
    temperature = max(float(np.mean(np.abs(scores))), 1e-9)
    worst_count = max(2, int(np.ceil(population * levy_fraction)))
    archive: dict[tuple[float, ...], tuple[float, np.ndarray]] = {}

    def add_to_archive(score: float, position: np.ndarray) -> None:
        if not np.isfinite(score):
            return
        key = tuple(np.round(position, 10))
        current = archive.get(key)
        if current is None or score < current[0]:
            archive[key] = (score, position.copy())

    for score, position in zip(candidate_scores, candidates):
        add_to_archive(float(score), position)

    for iteration in range(iterations):
        progress = (iteration + 1) / max(1, iterations)
        # Nonlinear decay preserves more global movement in the early half.
        a = 2.0 * (1.0 - progress) ** 1.5
        exploration_probability = 1.0 - progress
        improved = False
        for i in range(population):
            old_position = positions[i].copy()
            old_score = float(scores[i])
            r = rng.random(dim)
            A = 2.0 * a * r - a
            C = 2.0 * r
            inertia = 0.3 + 0.3 * rng.random(dim)
            if rng.random() < exploration_probability:
                random_idx = int(rng.integers(population))
                distance = np.abs(C * positions[random_idx] - old_position)
                proposal = positions[random_idx] - A * distance
            elif rng.random() < 0.5:
                distance = np.abs(C * best - old_position)
                proposal = best - inertia * A * distance
            else:
                distance = np.abs(best - old_position)
                l = progress * rng.uniform(-1.0, 1.0, size=dim)
                proposal = (
                    distance * np.exp(l) * np.cos(2.0 * np.pi * l)
                    + inertia * best
                )
            proposal = _clip(proposal, lower, upper)
            proposal_score = float(objective(proposal))
            evaluations += 1
            add_to_archive(proposal_score, proposal)

            accept = proposal_score < old_score
            if not accept and use_uphill_acceptance and temperature > 0:
                accept = rng.random() < np.exp(
                    -max(0.0, proposal_score - old_score) / temperature
                )
            if accept:
                positions[i] = proposal
                scores[i] = proposal_score
            if proposal_score < best_score:
                best = proposal.copy()
                best_score = proposal_score
                improved = True

        stale = 0 if improved else stale + 1
        if stale >= max(2, patience if patience > 0 else 3):
            worst_indices = np.argsort(scores)[-worst_count:]
            for idx in worst_indices:
                candidate = positions[idx] + (
                    (1.0 - progress) * 0.08 * span * _levy_step(dim, rng)
                )
                candidate = _clip(candidate, lower, upper)
                candidate_score = float(objective(candidate))
                evaluations += 1
                add_to_archive(candidate_score, candidate)
                if candidate_score < scores[idx]:
                    positions[idx] = candidate
                    scores[idx] = candidate_score
                if candidate_score < best_score:
                    best = candidate.copy()
                    best_score = candidate_score
            stale = 0

        convergence.append(best_score)
        if use_uphill_acceptance:
            temperature *= annealing_rate
        if patience > 0 and stale >= patience:
            stop_reason = "patience"
            break

    ordered_archive = sorted(archive.values(), key=lambda item: item[0])
    return OptimizationResult(
        best_position=best,
        best_score=best_score,
        convergence=convergence,
        evaluations=evaluations,
        stop_reason=stop_reason,
        archive_positions=np.vstack(
            [position for _, position in ordered_archive]
        ),
        archive_scores=np.asarray([score for score, _ in ordered_archive]),
    )
