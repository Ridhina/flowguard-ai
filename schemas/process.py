"""Pydantic schemas for Process Analysis (Stage 1)."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

ACTIVITY_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")


class ProcessInput(BaseModel):
    """Input payload for process analysis."""

    title: str = Field(default="Untitled Business Process", min_length=1, max_length=200)
    domain: Optional[str] = Field(default=None, max_length=100)
    process_text: str = Field(..., min_length=10, description="Plain-English description of the business process.")

    @field_validator("title", "process_text")
    @classmethod
    def strip_and_require_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class Actor(BaseModel):
    """A person, role, team, or system involved in the process."""

    id: str = Field(..., description="Stable actor identifier, e.g. ACTOR-001.")
    name: str = Field(..., min_length=1)
    role_type: Literal["human", "system", "organization", "external"] = Field(
        default="human",
        description="Category of the actor.",
    )
    description: str = Field(default="", description="Brief role description.")

    @field_validator("id")
    @classmethod
    def validate_actor_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not ACTIVITY_ID_PATTERN.match(cleaned):
            raise ValueError(f"Invalid actor id '{value}'. Must match {ACTIVITY_ID_PATTERN.pattern}.")
        return cleaned


class ProcessContext(BaseModel):
    """High-level operational context extracted from the process text."""

    domain: str = Field(..., min_length=1, description="Business domain, e.g. HR, Finance, Customer Support.")
    trigger: str = Field(..., min_length=1, description="What starts the process.")
    outcome: str = Field(..., min_length=1, description="Expected end state of the process.")
    systems_mentioned: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)


class Activity(BaseModel):
    """An atomic step extracted from the plain-English business process."""

    id: str = Field(..., description="Stable activity ID, e.g. ACT-001.")
    name: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    actor: str = Field(..., min_length=1, description="Primary actor responsible for this activity.")
    depends_on: list[str] = Field(
        default_factory=list,
        description="IDs of prerequisite activities in this process.",
    )
    source_quote: str = Field(
        ...,
        min_length=1,
        description="Verbatim quote from the input text supporting this activity.",
    )
    quote_verified: bool = Field(
        default=False,
        description="Set programmatically after checking whether source_quote exists in the input text.",
    )

    @field_validator("id")
    @classmethod
    def validate_activity_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not ACTIVITY_ID_PATTERN.match(cleaned):
            raise ValueError(f"Invalid activity id '{value}'. Must match {ACTIVITY_ID_PATTERN.pattern}.")
        return cleaned

    @field_validator("depends_on")
    @classmethod
    def deduplicate_depends_on(cls, values: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for item in values:
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                result.append(cleaned)
        return result


class DecisionBranch(BaseModel):
    """One possible branch of a decision point."""

    condition: str = Field(..., min_length=1)
    next_activity_id: Optional[str] = Field(
        default=None,
        description="Target activity ID if this branch routes to a specific extracted activity.",
    )


class DecisionPoint(BaseModel):
    """A conditional branching point in the process."""

    id: str = Field(..., description="Stable decision point ID, e.g. DEC-001.")
    question: str = Field(..., min_length=1)
    activity_id: Optional[str] = Field(
        default=None,
        description="Activity ID where this decision occurs, if applicable.",
    )
    branches: list[DecisionBranch] = Field(default_factory=list)
    source_quote: str = Field(..., min_length=1)
    quote_verified: bool = Field(default=False)

    @field_validator("id")
    @classmethod
    def validate_decision_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not ACTIVITY_ID_PATTERN.match(cleaned):
            raise ValueError(f"Invalid decision id '{value}'. Must match {ACTIVITY_ID_PATTERN.pattern}.")
        return cleaned


class ProcessAnalysis(BaseModel):
    """Validated output of Stage 1 (Process Analysis)."""

    process_summary: str = Field(..., min_length=1)
    context: ProcessContext
    actors: list[Actor] = Field(default_factory=list)
    activities: list[Activity] = Field(..., min_length=1)
    decision_points: list[DecisionPoint] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_ids_and_dependencies(self) -> "ProcessAnalysis":
        activity_ids: list[str] = [act.id for act in self.activities]
        if len(activity_ids) != len(set(activity_ids)):
            raise ValueError("Duplicate activity IDs found in ProcessAnalysis.")
        valid_ids = set(activity_ids)

        actor_ids = [actor.id for actor in self.actors]
        if len(actor_ids) != len(set(actor_ids)):
            raise ValueError("Duplicate actor IDs found in ProcessAnalysis.")

        decision_ids = [dp.id for dp in self.decision_points]
        if len(decision_ids) != len(set(decision_ids)):
            raise ValueError("Duplicate decision point IDs found in ProcessAnalysis.")

        for activity in self.activities:
            for dep_id in activity.depends_on:
                if dep_id == activity.id:
                    raise ValueError(f"Activity '{activity.id}' cannot depend on itself.")
                if dep_id not in valid_ids:
                    raise ValueError(
                        f"Activity '{activity.id}' depends on unknown activity ID '{dep_id}'."
                    )

        for dp in self.decision_points:
            if dp.activity_id is not None and dp.activity_id not in valid_ids:
                raise ValueError(
                    f"DecisionPoint '{dp.id}' references unknown activity_id '{dp.activity_id}'."
                )
            for branch in dp.branches:
                if branch.next_activity_id is not None and branch.next_activity_id not in valid_ids:
                    raise ValueError(
                        f"DecisionPoint '{dp.id}' branch '{branch.condition}' references unknown "
                        f"next_activity_id '{branch.next_activity_id}'."
                    )

        return self
