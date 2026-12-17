"""Pydantic schemas for data/gold/ sample processes and expected labels."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field, model_validator

from schemas.classification import ActivityLabel


class GoldVerificationStatus(str, Enum):
    """Tracks whether a gold file has been human-verified."""

    UNVERIFIED = "unverified"
    VERIFIED = "verified"


class GoldActivity(BaseModel):
    """Expected activity and classification label in a gold sample."""

    id: str = Field(..., min_length=1)
    name: str = Field(..., min_length=1)
    actor: str = Field(..., min_length=1)
    depends_on: list[str] = Field(default_factory=list)
    source_quote: str = Field(..., min_length=1)
    label: ActivityLabel
    personal_data: bool
    affects_individual: bool
    needs_review: bool

    @model_validator(mode="after")
    def validate_rule(self) -> "GoldActivity":
        if self.label == ActivityLabel.AI and self.affects_individual and not self.needs_review:
            raise ValueError(
                f"Gold activity '{self.id}' has label=AI and affects_individual=true, "
                "so needs_review must be true."
            )
        return self


class GoldSample(BaseModel):
    """Gold evaluation dataset entry stored under data/gold/."""

    sample_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    domain: str = Field(..., min_length=1)
    status: GoldVerificationStatus = GoldVerificationStatus.UNVERIFIED
    notes: str = Field(default="")
    process_text: str = Field(..., min_length=10)
    expected_activities: list[GoldActivity] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_dependencies(self) -> "GoldSample":
        ids = {act.id for act in self.expected_activities}
        if len(ids) != len(self.expected_activities):
            raise ValueError(f"Duplicate activity IDs in gold sample '{self.sample_id}'.")
        for act in self.expected_activities:
            for dep in act.depends_on:
                if dep not in ids:
                    raise ValueError(
                        f"Gold sample '{self.sample_id}' activity '{act.id}' references unknown "
                        f"dependency '{dep}'."
                    )
        return self
