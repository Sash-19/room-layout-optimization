from __future__ import annotations

from copy import deepcopy
from random import Random
from typing import Any

from ..floorplan.representation import FloorPlan, Room
from ..scoring.score import LayoutScorer, ScoreResult
from .base import OptimizationResult, clone_plan, score_rank
from .sampling import optimizer_settings, sample_pose


def polish_plan(
    plan: FloorPlan,
    scorer: LayoutScorer,
    config: dict[str, Any] | None = None,
    rng: Random | None = None,
) -> tuple[FloorPlan, ScoreResult, int, list[dict[str, Any]]]:
    """Coordinate-descent polish: re-place one item at a time and keep improvements.

    Greedy leaves an item in its original pose when no sampled candidate wins at
    placement time, and SA/GA stop at their budget. A short deterministic polish
    pass often recovers those last improvements. Returns the best plan, its score,
    evaluation count, and history entries for the optimizer report.
    """
    settings = optimizer_settings(config)
    polish_settings = settings.get("polish", {}) or {}
    passes = max(0, int(polish_settings.get("passes", 1)))
    candidates = max(1, int(polish_settings.get("candidates_per_item", 40)))
    current = clone_plan(plan)
    current_score = scorer.evaluate(current)
    evaluations = 1
    history: list[dict[str, Any]] = []
    if passes == 0:
        return current, current_score, evaluations, history

    rng = rng or Random(int(settings.get("seed", 0)) + 104729)
    for pass_index in range(passes):
        improved = False
        for index in range(len(current.room.furniture)):
            item = current.room.furniture[index]
            if item.locked:
                continue
            room = current.room
            others = [deepcopy(other) for offset, other in enumerate(room.furniture) if offset != index]
            best_item = None
            best_score = None
            for _ in range(candidates):
                candidate = sample_pose(room, item, others, rng, config)
                if candidate is None:
                    continue
                trial = FloorPlan(
                    room=Room(room.polygon, list(room.openings), [*others, candidate]),
                    scale=current.scale,
                    scale_mode=current.scale_mode,
                    camera_height=current.camera_height,
                    camera=deepcopy(current.camera),
                    metadata=deepcopy(current.metadata),
                )
                trial_score = scorer.evaluate(trial)
                evaluations += 1
                if best_score is None or score_rank(trial_score) > score_rank(best_score):
                    best_item = candidate
                    best_score = trial_score
            if best_item is None or score_rank(best_score) <= score_rank(current_score):
                continue
            furniture = [deepcopy(other) for other in room.furniture]
            furniture[index] = best_item
            current = FloorPlan(
                room=Room(room.polygon, list(room.openings), furniture),
                scale=current.scale,
                scale_mode=current.scale_mode,
                camera_height=current.camera_height,
                camera=deepcopy(current.camera),
                metadata=deepcopy(current.metadata),
            )
            current_score = best_score
            improved = True
            history.append(
                {
                    "evaluation": evaluations - 1,
                    "stage": f"polish:{item.cls}",
                    "pass": pass_index + 1,
                    "score": round(current_score.total, 4),
                    "feasible": current_score.feasible,
                    "violations": len(current_score.violations),
                }
            )
        if not improved:
            break
    return current, current_score, evaluations, history


def polish_result(
    result: OptimizationResult,
    scorer: LayoutScorer,
    config: dict[str, Any] | None = None,
    rng: Random | None = None,
) -> OptimizationResult:
    """Apply :func:`polish_plan` to an optimizer result and merge the diagnostics."""
    plan, score, evaluations, history = polish_plan(result.best_plan, scorer, config, rng)
    result.evaluations += evaluations
    result.history.extend(history)
    if score_rank(score) > score_rank(result.best_score):
        result.best_plan = plan
        result.best_score = score
    return result
