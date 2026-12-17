"""Unit tests for gold dataset evaluation metrics."""

from __future__ import annotations

from core.metrics import evaluate_predictions
from schemas.classification import ActivityClassification, ActivityLabel, ClassificationResult
from schemas.gold import GoldActivity, GoldSample, GoldVerificationStatus
from schemas.process import Activity, ProcessAnalysis, ProcessContext, ProcessInput
from schemas.run import FlowGuardRun, RunMetadata


def test_evaluate_predictions_reports_precision_recall_accuracy_and_unverified() -> None:
    gold = GoldSample(
        sample_id="hr_leave",
        title="HR Leave",
        domain="HR",
        status=GoldVerificationStatus.UNVERIFIED,
        process_text="Employee submits leave request. System checks balance.",
        expected_activities=[
            GoldActivity(
                id="ACT-001",
                name="Submit leave request",
                actor="Employee",
                depends_on=[],
                source_quote="Employee submits leave request",
                label=ActivityLabel.HUMAN,
                personal_data=True,
                affects_individual=True,
                needs_review=False,
            ),
            GoldActivity(
                id="ACT-002",
                name="Check leave balance",
                actor="HRIS",
                depends_on=["ACT-001"],
                source_quote="System checks balance",
                label=ActivityLabel.AUTOMATION,
                personal_data=True,
                affects_individual=True,
                needs_review=False,
            ),
        ],
    )

    analysis = ProcessAnalysis(
        process_summary="HR Leave",
        context=ProcessContext(domain="HR", trigger="Request", outcome="Checked"),
        activities=[
            Activity(
                id="ACT-001",
                name="Submit leave request",
                description="Employee submits leave request",
                actor="Employee",
                depends_on=[],
                source_quote="Employee submits leave request",
                quote_verified=True,
            ),
            Activity(
                id="ACT-002",
                name="Check leave balance",
                description="Check balance",
                actor="HRIS",
                depends_on=["ACT-001"],
                source_quote="System checks balance",
                quote_verified=True,
            ),
            Activity(
                id="ACT-003",
                name="Extra unrequested step",
                description="Noise",
                actor="System",
                depends_on=["ACT-002"],
                source_quote="System checks balance",
                quote_verified=True,
            ),
        ],
    )
    classification = ClassificationResult(
        classifications=[
            ActivityClassification(
                activity_id="ACT-001",
                label=ActivityLabel.HUMAN,
                reason="Human submits form.",
                personal_data=True,
                affects_individual=True,
                needs_review=False,
            ),
            ActivityClassification(
                activity_id="ACT-002",
                label=ActivityLabel.AI,  # Intentionally wrong vs gold AUTOMATION
                reason="Wrongly labeled AI.",
                personal_data=True,
                affects_individual=True,
                needs_review=True,
            ),
            ActivityClassification(
                activity_id="ACT-003",
                label=ActivityLabel.AUTOMATION,
                reason="Extra.",
                personal_data=False,
                affects_individual=False,
                needs_review=False,
            ),
        ]
    )

    run = FlowGuardRun.build(
        metadata=RunMetadata(run_id="r1", provider="mock", model="mock"),
        process_input=ProcessInput(title="HR Leave", process_text=gold.process_text),
        analysis=analysis,
        classification=classification,
    )

    report = evaluate_predictions([gold], {"hr_leave": run})
    assert report.total_gold_files == 1
    assert report.unverified_gold_files == 1
    assert report.verified_gold_files == 0
    assert report.evaluated_samples == 1
    assert report.macro_recall == 1.0
    assert round(report.macro_precision, 2) == 0.67
    assert report.overall_classification_accuracy == 0.5
