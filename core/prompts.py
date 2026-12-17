"""Prompt builders for Process Analysis and Activity Classification."""

from __future__ import annotations

from schemas.classification import ClassificationInput
from schemas.process import ProcessInput

PROCESS_ANALYSIS_SYSTEM_PROMPT = """You are a senior business process analyst for FlowGuard AI.
Your job is to parse a plain-English business process into structured components.

Strict rules:
1. Extract atomic, ordered activities with stable IDs: ACT-001, ACT-002, ACT-003, ...
2. Extract actors with stable IDs: ACTOR-001, ACTOR-002, ...
3. Extract process context (domain, trigger, outcome, systems_mentioned, assumptions).
4. Extract decision points with stable IDs: DEC-001, DEC-002, ...
5. Every activity and decision point MUST include a `source_quote` copied VERBATIM (word-for-word substring) from the user's process text. Do not paraphrase `source_quote`.
6. In `depends_on`, ONLY reference real activity IDs from your `activities` list. Never invent IDs or create self-dependencies.
7. In decision_points, `activity_id` and `branches[].next_activity_id` must be null or reference real activity IDs from your `activities` list.
8. Set `quote_verified` to false (the application verifies quotes deterministically in code).
9. Return strictly valid JSON matching the requested schema."""

CLASSIFICATION_SYSTEM_PROMPT = """You are a workflow automation and compliance pre-screening analyst for FlowGuard AI.
Classify every extracted activity into exactly one execution label:
- AI: Requires judgment, natural-language understanding, unstructured document analysis, summarization, scoring, or probabilistic reasoning.
- HUMAN: Requires human accountability, interpersonal interaction, physical action, formal sign-off, or discretionary approval.
- AUTOMATION: Deterministic rule-based step, CRUD operation, notification, database lookup, or API/script execution with fixed logic.

For each activity, also set:
- `reason`: A concise 1-sentence justification for the label.
- `personal_data`: true if the step collects, reads, stores, or processes personal data (names, emails, IDs, HR records, financial/health details, etc.).
- `affects_individual`: true if the step evaluates, scores, approves, rejects, or otherwise makes/informs a decision affecting an individual person.
- `needs_review`: true if human review/oversight is advisable (mandatory if label is AI and affects_individual is true).
- `review_reasons`: short list of reasons if needs_review is true, otherwise [].

Strict rules:
1. Include one classification object for EVERY activity ID in the provided analysis.
2. `activity_id` MUST match the exact activity IDs provided (e.g. ACT-001).
3. Return strictly valid JSON matching the requested schema."""


def build_process_analysis_user_prompt(
    process_input: ProcessInput,
    *,
    retry_feedback: str | None = None,
) -> str:
    """Create the Stage 1 prompt."""
    domain_hint = process_input.domain or "Infer from text"
    prompt = (
        f"Process Title: {process_input.title}\n"
        f"Domain Hint: {domain_hint}\n\n"
        f"Business Process Text:\n\"\"\"\n{process_input.process_text}\n\"\"\"\n"
    )
    if retry_feedback:
        prompt += (
            "\nPREVIOUS ATTEMPT FAILED VALIDATION. Fix this issue strictly:\n"
            f"{retry_feedback}\n"
        )
    return prompt


def build_classification_user_prompt(
    classification_input: ClassificationInput,
    *,
    retry_feedback: str | None = None,
) -> str:
    """Create the Stage 2 prompt."""
    activities_summary = "\n".join(
        f"- {act.id}: {act.name} | Actor: {act.actor} | Depends on: {act.depends_on} | "
        f"Description: {act.description} | Quote: \"{act.source_quote}\""
        for act in classification_input.analysis.activities
    )
    prompt = (
        f"Process Summary: {classification_input.analysis.process_summary}\n"
        f"Domain: {classification_input.analysis.context.domain}\n\n"
        f"Original Process Text:\n\"\"\"\n{classification_input.process_text}\n\"\"\"\n\n"
        f"Extracted Activities to Classify (classify ALL {len(classification_input.analysis.activities)}):\n"
        f"{activities_summary}\n"
    )
    if retry_feedback:
        prompt += (
            "\nPREVIOUS ATTEMPT FAILED VALIDATION. Fix this issue strictly:\n"
            f"{retry_feedback}\n"
        )
    return prompt
