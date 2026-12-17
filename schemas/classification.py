"""Pydantic schemas for Activity Classification (Stage 2)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator

from schemas.process import ProcessAnalysis


class ActivityLabel(str, Enum):
    """Execution classification label for a process activity."""

    AI = "AI"
    HUMAN = "HUMAN"
    AUTOMATION = "AUTOMATION"


class ClassificationInput(BaseModel):
    """Input payload for the activity classification stage."""

    process_text: str = Field(..., min_length=10)
    analysis: ProcessAnalysis


class ActivityClassification(BaseModel):
    """Classification and compliance pre-screening flags for one activity."""

    activity_id: str = Field(..., min_length=1)
    label: ActivityLabel
    reason: str = Field(..., min_length=1, description="Short justification for the chosen label.")
    personal_data: bool = Field(
        ...,
        description="True if the activity processes personal or sensitive data.",
    )
    affects_individual: bool = Field(
        ...,
        description="True if the activity makes or informs a decision affecting an individual.",
    )
    needs_review: bool = Field(
        ...,
        description="True if human review or oversight is required.",
    )
    review_reasons: list[str] = Field(
        default_factory=list,
        description="Programmatic or model explanations for why needs_review is set.",
    )

    @model_validator(mode="after")
    def enforce_ai_individual_review_rule(self) -> "ActivityClassification":
        """Enforce code invariant: AI + affects_individual=True => needs_review=True."""
        if self.label == ActivityLabel.AI and self.affects_individual:
            self.needs_review = True
            rule_note = "Rule: AI activity with affects_individual=true requires needs_review=true."
            if rule_note not in self.review_reasons:
                self.review_reasons.append(rule_note)
        return self


class ClassificationResult(BaseModel):
    """Validated output of Stage 2 (Activity Classification)."""

    classifications: list[ActivityClassification] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_unique_activity_ids(self) -> "ClassificationResult":
        ids = [item.activity_id for item in self.classifications]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate activity_id entries in ClassificationResult.")
        return self
