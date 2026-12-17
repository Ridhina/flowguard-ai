"""Deterministic reliability checks and code rules for FlowGuard AI."""

from __future__ import annotations

import re

from schemas.classification import ActivityClassification, ActivityLabel, ClassificationResult
from schemas.process import ProcessAnalysis


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def verify_source_quote(quote: str, process_text: str) -> bool:
    """Verify that `quote` exists in `process_text` (case-insensitive, normalized whitespace)."""
    if not quote or not process_text:
        return False

    cleaned_quote = quote.strip().strip('"').strip("'").strip()
    norm_quote = _normalize_whitespace(cleaned_quote).lower()
    norm_text = _normalize_whitespace(process_text).lower()

    if not norm_quote:
        return False
    return norm_quote in norm_text


def verify_analysis_quotes(
    analysis: ProcessAnalysis,
    process_text: str,
) -> tuple[ProcessAnalysis, list[str]]:
    """Populate `quote_verified` on all activities and decision points and return warnings."""
    warnings: list[str] = []
    updated_activities = []

    for act in analysis.activities:
        is_valid = verify_source_quote(act.source_quote, process_text)
        updated_activities.append(act.model_copy(update={"quote_verified": is_valid}))
        if not is_valid:
            warnings.append(
                f"Unverified quote for activity {act.id} ('{act.name}'): "
                f"'{act.source_quote}' was not found in the input text."
            )

    updated_decisions = []
    for dp in analysis.decision_points:
        is_valid = verify_source_quote(dp.source_quote, process_text)
        updated_decisions.append(dp.model_copy(update={"quote_verified": is_valid}))
        if not is_valid:
            warnings.append(
                f"Unverified quote for decision point {dp.id}: "
                f"'{dp.source_quote}' was not found in the input text."
            )

    updated_analysis = analysis.model_copy(
        update={
            "activities": updated_activities,
            "decision_points": updated_decisions,
        }
    )
    return updated_analysis, warnings


def validate_classification_coverage(
    analysis: ProcessAnalysis,
    classification: ClassificationResult,
) -> ClassificationResult:
    """Verify all extracted activities are classified and enforce deterministic rules."""
    expected_ids = [act.id for act in analysis.activities]
    expected_set = set(expected_ids)
    by_id: dict[str, ActivityClassification] = {}

    for item in classification.classifications:
        if item.activity_id not in expected_set:
            raise ValueError(
                f"Classification references unknown activity_id '{item.activity_id}'."
            )
        by_id[item.activity_id] = item

    missing = [act_id for act_id in expected_ids if act_id not in by_id]
    if missing:
        raise ValueError(
            f"Classification is missing entries for extracted activity IDs: {', '.join(missing)}."
        )

    ordered: list[ActivityClassification] = []
    for act_id in expected_ids:
        item = by_id[act_id]
        # Re-apply deterministic code rule explicitly.
        if item.label == ActivityLabel.AI and item.affects_individual and not item.needs_review:
            reasons = list(item.review_reasons)
            rule_note = "Rule: AI activity with affects_individual=true requires needs_review=true."
            if rule_note not in reasons:
                reasons.append(rule_note)
            item = item.model_copy(update={"needs_review": True, "review_reasons": reasons})
        ordered.append(item)

    return ClassificationResult(classifications=ordered)
