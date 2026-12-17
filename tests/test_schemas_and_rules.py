"""Unit tests for Pydantic schemas, ID/dependency checks, quote verification, and code rules."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from core.config import PROJECT_ROOT
from core.storage import load_gold_samples
from core.validators import verify_analysis_quotes, verify_source_quote
from schemas.classification import ActivityClassification, ActivityLabel
from schemas.gold import GoldVerificationStatus
from schemas.process import (
    Activity,
    Actor,
    DecisionBranch,
    DecisionPoint,
    ProcessAnalysis,
    ProcessContext,
)


def _sample_context() -> ProcessContext:
    return ProcessContext(
        domain="HR",
        trigger="Employee submits leave form",
        outcome="Leave approved or rejected",
        systems_mentioned=["HRIS"],
    )


def test_process_analysis_rejects_unknown_dependency() -> None:
    with pytest.raises(ValidationError, match="unknown activity ID 'ACT-999'"):
        ProcessAnalysis(
            process_summary="Leave process",
            context=_sample_context(),
            actors=[Actor(id="ACTOR-001", name="Employee", role_type="human")],
            activities=[
                Activity(
                    id="ACT-001",
                    name="Submit request",
                    description="Submit request",
                    actor="Employee",
                    depends_on=["ACT-999"],
                    source_quote="Employee submits request",
                )
            ],
        )


def test_process_analysis_rejects_self_dependency() -> None:
    with pytest.raises(ValidationError, match="cannot depend on itself"):
        ProcessAnalysis(
            process_summary="Leave process",
            context=_sample_context(),
            activities=[
                Activity(
                    id="ACT-001",
                    name="Submit request",
                    description="Submit request",
                    actor="Employee",
                    depends_on=["ACT-001"],
                    source_quote="Employee submits request",
                )
            ],
        )


def test_process_analysis_rejects_invalid_decision_target() -> None:
    with pytest.raises(ValidationError, match="unknown next_activity_id 'ACT-404'"):
        ProcessAnalysis(
            process_summary="Leave process",
            context=_sample_context(),
            activities=[
                Activity(
                    id="ACT-001",
                    name="Check balance",
                    description="Check balance",
                    actor="HRIS",
                    depends_on=[],
                    source_quote="Check balance",
                )
            ],
            decision_points=[
                DecisionPoint(
                    id="DEC-001",
                    question="Enough balance?",
                    activity_id="ACT-001",
                    branches=[DecisionBranch(condition="No", next_activity_id="ACT-404")],
                    source_quote="If enough balance",
                )
            ],
        )


def test_source_quote_verification_flags_missing_quote() -> None:
    text = "The employee submits a leave form.\nThe system checks the leave balance."
    assert verify_source_quote("The employee submits a leave form.", text) is True
    assert verify_source_quote('  "checks the   leave balance" ', text) is True
    assert verify_source_quote("Manager signs a paper check", text) is False

    analysis = ProcessAnalysis(
        process_summary="Leave process",
        context=_sample_context(),
        activities=[
            Activity(
                id="ACT-001",
                name="Submit form",
                description="Submit form",
                actor="Employee",
                depends_on=[],
                source_quote="The employee submits a leave form.",
            ),
            Activity(
                id="ACT-002",
                name="Sign paper",
                description="Hallucinated step",
                actor="Manager",
                depends_on=["ACT-001"],
                source_quote="Manager signs a paper check",
            ),
        ],
    )
    verified, warnings = verify_analysis_quotes(analysis, text)
    assert verified.activities[0].quote_verified is True
    assert verified.activities[1].quote_verified is False
    assert len(warnings) == 1
    assert "ACT-002" in warnings[0]


def test_rule_ai_and_affects_individual_forces_needs_review() -> None:
    cls_ai = ActivityClassification(
        activity_id="ACT-001",
        label=ActivityLabel.AI,
        reason="Uses LLM to score candidate resume.",
        personal_data=True,
        affects_individual=True,
        needs_review=False,
    )
    assert cls_ai.needs_review is True
    assert any("needs_review=true" in r for r in cls_ai.review_reasons)

    # Non-AI activity with affects_individual=True is not forced to needs_review=True
    cls_human = ActivityClassification(
        activity_id="ACT-002",
        label=ActivityLabel.HUMAN,
        reason="Human manager approves.",
        personal_data=True,
        affects_individual=True,
        needs_review=False,
    )
    assert cls_human.needs_review is False


def test_gold_files_valid_unverified_and_quotes_exist() -> None:
    gold_dir = PROJECT_ROOT / "data" / "gold"
    samples = load_gold_samples(gold_dir)
    assert len(samples) == 5
    expected_ids = {"customer_complaint", "hiring", "hr_leave", "invoice_processing", "loan_approval"}
    assert {s.sample_id for s in samples} == expected_ids

    for sample in samples:
        assert sample.status == GoldVerificationStatus.UNVERIFIED
        for act in sample.expected_activities:
            assert verify_source_quote(act.source_quote, sample.process_text), (
                f"Gold sample {sample.sample_id} activity {act.id} quote not found in process_text"
            )
