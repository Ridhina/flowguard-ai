"""Unit tests for local JSON run storage."""

from __future__ import annotations

from pathlib import Path

from core.analyzer import FlowGuardAnalyzer
from core.storage import list_runs, load_run, save_run
from schemas.classification import ActivityClassification, ActivityLabel, ClassificationResult
from schemas.process import Activity, ProcessAnalysis, ProcessContext, ProcessInput
from tests.conftest import MockLLMClient


def test_save_list_and_load_run(tmp_path: Path) -> None:
    analysis = ProcessAnalysis(
        process_summary="Simple workflow",
        context=ProcessContext(
            domain="Operations",
            trigger="Email received",
            outcome="Ticket logged",
        ),
        activities=[
            Activity(
                id="ACT-001",
                name="Log ticket",
                description="Log incoming email as ticket",
                actor="System",
                depends_on=[],
                source_quote="Email received and ticket logged",
            )
        ],
    )
    classification = ClassificationResult(
        classifications=[
            ActivityClassification(
                activity_id="ACT-001",
                label=ActivityLabel.AUTOMATION,
                reason="Rule-based email-to-ticket creation.",
                personal_data=False,
                affects_individual=False,
                needs_review=False,
            )
        ]
    )

    analyzer = FlowGuardAnalyzer(MockLLMClient([analysis, classification]))
    run = analyzer.run(
        ProcessInput(
            title="Support Intake",
            process_text="Email received and ticket logged automatically.",
        )
    )

    saved_file = save_run(run, tmp_path)
    assert saved_file.exists()

    found = list_runs(tmp_path)
    assert found == [saved_file]

    reloaded = load_run(saved_file)
    assert reloaded.metadata.run_id == run.metadata.run_id
    assert reloaded.activities_merged[0].label == ActivityLabel.AUTOMATION
    assert reloaded.saved_path == str(saved_file)
