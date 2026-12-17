"""Unit tests for FlowGuardAnalyzer pipeline and retry-once error handling."""

from __future__ import annotations

import pytest

from core.analyzer import AnalysisPipelineError, FlowGuardAnalyzer
from llm.base import LLMConfigurationError, LLMOutputError
from schemas.classification import ActivityClassification, ActivityLabel, ClassificationResult
from schemas.process import Activity, Actor, ProcessAnalysis, ProcessContext, ProcessInput
from tests.conftest import MockLLMClient


def _sample_input() -> ProcessInput:
    return ProcessInput(
        title="Loan Screening",
        domain="Finance",
        process_text=(
            "Applicant submits loan form. System pulls credit score. "
            "AI model scores applicant risk. Officer reviews decision."
        ),
    )


def _valid_analysis() -> ProcessAnalysis:
    return ProcessAnalysis(
        process_summary="Loan application screening workflow.",
        context=ProcessContext(
            domain="Finance",
            trigger="Applicant submits loan form",
            outcome="Officer reviews decision",
            systems_mentioned=["Credit Bureau"],
        ),
        actors=[
            Actor(id="ACTOR-001", name="Applicant", role_type="external"),
            Actor(id="ACTOR-002", name="AI Risk Model", role_type="system"),
        ],
        activities=[
            Activity(
                id="ACT-001",
                name="Submit loan form",
                description="Applicant submits loan form",
                actor="Applicant",
                depends_on=[],
                source_quote="Applicant submits loan form",
            ),
            Activity(
                id="ACT-002",
                name="Score applicant risk",
                description="AI model scores risk",
                actor="AI Risk Model",
                depends_on=["ACT-001"],
                source_quote="AI model scores applicant risk",
            ),
        ],
    )


def _valid_classification() -> ClassificationResult:
    return ClassificationResult(
        classifications=[
            ActivityClassification(
                activity_id="ACT-001",
                label=ActivityLabel.HUMAN,
                reason="Applicant manually fills and submits the form.",
                personal_data=True,
                affects_individual=True,
                needs_review=False,
            ),
            ActivityClassification(
                activity_id="ACT-002",
                label=ActivityLabel.AI,
                reason="AI evaluates unstructured credit risk.",
                personal_data=True,
                affects_individual=True,
                needs_review=False,  # Deliberately false to verify runtime rule enforcement
            ),
        ]
    )


def test_analyzer_happy_path_enforces_rules_and_verifies_quotes() -> None:
    mock_llm = MockLLMClient([_valid_analysis(), _valid_classification()])
    analyzer = FlowGuardAnalyzer(mock_llm)

    run = analyzer.run(_sample_input())

    assert len(mock_llm.calls) == 2
    assert run.metadata.attempts_stage_1 == 1
    assert run.metadata.attempts_stage_2 == 1
    assert run.warnings == []
    assert len(run.activities_merged) == 2
    assert run.activities_merged[0].quote_verified is True
    assert run.activities_merged[1].label == ActivityLabel.AI
    assert run.activities_merged[1].needs_review is True


def test_analyzer_retries_once_on_invalid_stage1_output() -> None:
    mock_llm = MockLLMClient(
        [
            LLMOutputError("Malformed JSON"),
            _valid_analysis(),
            _valid_classification(),
        ]
    )
    analyzer = FlowGuardAnalyzer(mock_llm)

    run = analyzer.run(_sample_input())

    assert len(mock_llm.calls) == 3
    assert run.metadata.attempts_stage_1 == 2
    assert run.metadata.attempts_stage_2 == 1
    assert "PREVIOUS ATTEMPT FAILED VALIDATION" in mock_llm.calls[1]["user_prompt"]


def test_analyzer_retries_once_on_mismatched_classification_ids() -> None:
    bad_classification = ClassificationResult(
        classifications=[
            ActivityClassification(
                activity_id="ACT-001",
                label=ActivityLabel.HUMAN,
                reason="Manual submission.",
                personal_data=True,
                affects_individual=True,
                needs_review=False,
            )
            # Missing ACT-002!
        ]
    )
    mock_llm = MockLLMClient([_valid_analysis(), bad_classification, _valid_classification()])
    analyzer = FlowGuardAnalyzer(mock_llm)

    run = analyzer.run(_sample_input())

    assert len(mock_llm.calls) == 3
    assert run.metadata.attempts_stage_2 == 2
    assert "ACT-002" in mock_llm.calls[2]["user_prompt"]


def test_analyzer_raises_clear_error_after_single_retry_exhausted() -> None:
    mock_llm = MockLLMClient(
        [
            LLMOutputError("Bad JSON attempt 1"),
            LLMOutputError("Bad JSON attempt 2"),
        ]
    )
    analyzer = FlowGuardAnalyzer(mock_llm)

    with pytest.raises(AnalysisPipelineError, match="failed after 1 retry"):
        analyzer.run(_sample_input())

    assert len(mock_llm.calls) == 2


def test_analyzer_does_not_retry_configuration_error() -> None:
    mock_llm = MockLLMClient([LLMConfigurationError("Missing API key")])
    analyzer = FlowGuardAnalyzer(mock_llm)

    with pytest.raises(AnalysisPipelineError, match="Configuration error"):
        analyzer.run(_sample_input())

    assert len(mock_llm.calls) == 1
