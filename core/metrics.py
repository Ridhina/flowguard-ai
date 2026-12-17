"""Evaluation metrics comparing predicted runs against data/gold/."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Sequence

from pydantic import BaseModel, Field

from schemas.gold import GoldSample, GoldVerificationStatus
from schemas.run import ClassifiedActivityView, FlowGuardRun


class ActivityMatchDetail(BaseModel):
    """Details for one matched predicted-to-gold activity pair."""

    gold_id: str
    gold_name: str
    predicted_id: str
    predicted_name: str
    similarity: float
    gold_label: str
    predicted_label: str
    label_correct: bool


class SampleEvaluation(BaseModel):
    """Evaluation result for a single gold sample."""

    sample_id: str
    title: str
    status: GoldVerificationStatus
    gold_count: int
    predicted_count: int
    matched_count: int
    precision: float
    recall: float
    f1: float
    classification_accuracy: float
    matches: list[ActivityMatchDetail] = Field(default_factory=list)


class EvaluationReport(BaseModel):
    """Aggregated evaluation report across gold samples."""

    total_gold_files: int
    unverified_gold_files: int
    verified_gold_files: int
    evaluated_samples: int
    macro_precision: float
    macro_recall: float
    macro_f1: float
    overall_classification_accuracy: float
    samples: list[SampleEvaluation] = Field(default_factory=list)


def _normalize_name(name: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", name.lower()).strip()


def name_similarity(a: str, b: str) -> float:
    """Compute combined token-Jaccard and sequence similarity in [0.0, 1.0]."""
    norm_a = _normalize_name(a)
    norm_b = _normalize_name(b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0

    tokens_a = set(norm_a.split())
    tokens_b = set(norm_b.split())
    jaccard = len(tokens_a & tokens_b) / len(tokens_a | tokens_b) if (tokens_a | tokens_b) else 0.0
    seq = SequenceMatcher(None, norm_a, norm_b).ratio()
    return 0.5 * jaccard + 0.5 * seq


def evaluate_sample(
    gold: GoldSample,
    predicted_activities: Sequence[ClassifiedActivityView],
    *,
    similarity_threshold: float = 0.5,
) -> SampleEvaluation:
    """Evaluate predicted activities for one gold sample using greedy best 1-to-1 matching."""
    candidates: list[tuple[float, int, int]] = []
    for g_idx, g_act in enumerate(gold.expected_activities):
        for p_idx, p_act in enumerate(predicted_activities):
            score = name_similarity(g_act.name, p_act.name)
            if score >= similarity_threshold:
                candidates.append((score, g_idx, p_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_gold: set[int] = set()
    matched_pred: set[int] = set()
    matches: list[ActivityMatchDetail] = []

    for score, g_idx, p_idx in candidates:
        if g_idx in matched_gold or p_idx in matched_pred:
            continue
        matched_gold.add(g_idx)
        matched_pred.add(p_idx)
        g_act = gold.expected_activities[g_idx]
        p_act = predicted_activities[p_idx]
        matches.append(
            ActivityMatchDetail(
                gold_id=g_act.id,
                gold_name=g_act.name,
                predicted_id=p_act.id,
                predicted_name=p_act.name,
                similarity=round(score, 3),
                gold_label=g_act.label.value,
                predicted_label=p_act.label.value,
                label_correct=(g_act.label == p_act.label),
            )
        )

    gold_count = len(gold.expected_activities)
    pred_count = len(predicted_activities)
    matched_count = len(matches)

    precision = matched_count / pred_count if pred_count > 0 else 0.0
    recall = matched_count / gold_count if gold_count > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    correct_labels = sum(1 for m in matches if m.label_correct)
    cls_acc = correct_labels / matched_count if matched_count > 0 else 0.0

    return SampleEvaluation(
        sample_id=gold.sample_id,
        title=gold.title,
        status=gold.status,
        gold_count=gold_count,
        predicted_count=pred_count,
        matched_count=matched_count,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        classification_accuracy=round(cls_acc, 4),
        matches=matches,
    )


def evaluate_predictions(
    gold_samples: Sequence[GoldSample],
    predictions_by_sample_id: dict[str, FlowGuardRun],
    *,
    similarity_threshold: float = 0.5,
) -> EvaluationReport:
    """Compute evaluation metrics across all gold samples that have predictions."""
    total_gold = len(gold_samples)
    unverified_gold = sum(
        1 for g in gold_samples if g.status == GoldVerificationStatus.UNVERIFIED
    )
    verified_gold = total_gold - unverified_gold

    sample_evals: list[SampleEvaluation] = []
    total_matched = 0
    total_correct_labels = 0

    for gold in gold_samples:
        run = predictions_by_sample_id.get(gold.sample_id)
        if run is None:
            continue
        ev = evaluate_sample(
            gold,
            run.activities_merged,
            similarity_threshold=similarity_threshold,
        )
        sample_evals.append(ev)
        total_matched += ev.matched_count
        total_correct_labels += sum(1 for m in ev.matches if m.label_correct)

    n_eval = len(sample_evals)
    macro_precision = sum(s.precision for s in sample_evals) / n_eval if n_eval else 0.0
    macro_recall = sum(s.recall for s in sample_evals) / n_eval if n_eval else 0.0
    macro_f1 = sum(s.f1 for s in sample_evals) / n_eval if n_eval else 0.0
    overall_cls_acc = total_correct_labels / total_matched if total_matched else 0.0

    return EvaluationReport(
        total_gold_files=total_gold,
        unverified_gold_files=unverified_gold,
        verified_gold_files=verified_gold,
        evaluated_samples=n_eval,
        macro_precision=round(macro_precision, 4),
        macro_recall=round(macro_recall, 4),
        macro_f1=round(macro_f1, 4),
        overall_classification_accuracy=round(overall_cls_acc, 4),
        samples=sample_evals,
    )
