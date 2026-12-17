"""Pydantic schemas for persisted FlowGuard AI run files."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field

from schemas.classification import ActivityClassification, ActivityLabel, ClassificationResult
from schemas.process import Activity, ProcessAnalysis, ProcessInput


class ClassifiedActivityView(BaseModel):
    """Merged view of an extracted activity and its classification."""

    id: str
    name: str
    description: str
    actor: str
    depends_on: list[str] = Field(default_factory=list)
    source_quote: str
    quote_verified: bool
    label: ActivityLabel
    reason: str
    personal_data: bool
    affects_individual: bool
    needs_review: bool
    review_reasons: list[str] = Field(default_factory=list)


class RunMetadata(BaseModel):
    """Execution metadata for a local JSON run file."""

    run_id: str
    created_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider: str
    model: str
    attempts_stage_1: int = Field(default=1, ge=1, le=2)
    attempts_stage_2: int = Field(default=1, ge=1, le=2)
    phase: str = "phase-1"


class FlowGuardRun(BaseModel):
    """Complete persisted Phase 1 run artifact."""

    metadata: RunMetadata
    input: ProcessInput
    analysis: ProcessAnalysis
    classification: ClassificationResult
    activities_merged: list[ClassifiedActivityView] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    saved_path: Optional[str] = None

    @classmethod
    def build(
        cls,
        *,
        metadata: RunMetadata,
        process_input: ProcessInput,
        analysis: ProcessAnalysis,
        classification: ClassificationResult,
        warnings: Optional[list[str]] = None,
    ) -> "FlowGuardRun":
        by_id: dict[str, ActivityClassification] = {
            c.activity_id: c for c in classification.classifications
        }
        merged: list[ClassifiedActivityView] = []
        for act in analysis.activities:
            c = by_id[act.id]
            merged.append(
                ClassifiedActivityView(
                    id=act.id,
                    name=act.name,
                    description=act.description,
                    actor=act.actor,
                    depends_on=act.depends_on,
                    source_quote=act.source_quote,
                    quote_verified=act.quote_verified,
                    label=c.label,
                    reason=c.reason,
                    personal_data=c.personal_data,
                    affects_individual=c.affects_individual,
                    needs_review=c.needs_review,
                    review_reasons=c.review_reasons,
                )
            )
        return cls(
            metadata=metadata,
            input=process_input,
            analysis=analysis,
            classification=classification,
            activities_merged=merged,
            warnings=warnings or [],
        )
