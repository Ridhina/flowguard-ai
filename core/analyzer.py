"""Phase 1 analysis and classification pipeline with single-retry reliability."""

from __future__ import annotations

import uuid
from typing import Callable, TypeVar

from core.prompts import (
    CLASSIFICATION_SYSTEM_PROMPT,
    PROCESS_ANALYSIS_SYSTEM_PROMPT,
    build_classification_user_prompt,
    build_process_analysis_user_prompt,
)
from core.validators import validate_classification_coverage, verify_analysis_quotes
from llm.base import (
    LLMClient,
    LLMConfigurationError,
    LLMOutputError,
    LLMProviderError,
)
from schemas.classification import ClassificationInput, ClassificationResult
from schemas.process import ProcessAnalysis, ProcessInput
from schemas.run import FlowGuardRun, RunMetadata

T = TypeVar("T")


class AnalysisPipelineError(Exception):
    """User-facing error raised when Phase 1 analysis cannot complete."""


class FlowGuardAnalyzer:
    """Runs Stage 1 (Process Analysis) and Stage 2 (Classification) with reliability checks."""

    def __init__(self, llm_client: LLMClient) -> None:
        self._llm = llm_client

    def _run_with_single_retry(
        self,
        *,
        stage_name: str,
        fn: Callable[[str | None], T],
    ) -> tuple[T, int]:
        """Execute a stage; on invalid LLM output, retry once before failing clearly."""
        last_error: Exception | None = None
        retry_feedback: str | None = None

        for attempt in (1, 2):
            try:
                result = fn(retry_feedback)
                return result, attempt
            except (LLMOutputError, ValueError) as exc:
                last_error = exc
                retry_feedback = str(exc)
                if attempt == 2:
                    raise AnalysisPipelineError(
                        f"{stage_name} failed after 1 retry due to invalid LLM output: {last_error}"
                    ) from exc
            except LLMConfigurationError as exc:
                raise AnalysisPipelineError(f"Configuration error: {exc}") from exc
            except LLMProviderError as exc:
                raise AnalysisPipelineError(f"LLM API error during {stage_name}: {exc}") from exc

        raise AnalysisPipelineError(f"{stage_name} failed: {last_error}")

    def analyze_process(self, process_input: ProcessInput) -> tuple[ProcessAnalysis, int, list[str]]:
        """Stage 1: Extract activities, actors, context, decision points, and dependencies."""

        def _call(retry_feedback: str | None) -> ProcessAnalysis:
            return self._llm.generate_structured(
                system_prompt=PROCESS_ANALYSIS_SYSTEM_PROMPT,
                user_prompt=build_process_analysis_user_prompt(
                    process_input,
                    retry_feedback=retry_feedback,
                ),
                response_model=ProcessAnalysis,
                temperature=0.1,
            )

        analysis, attempts = self._run_with_single_retry(
            stage_name="Process Analysis",
            fn=_call,
        )
        verified_analysis, warnings = verify_analysis_quotes(
            analysis,
            process_input.process_text,
        )
        return verified_analysis, attempts, warnings

    def classify_activities(
        self,
        classification_input: ClassificationInput,
    ) -> tuple[ClassificationResult, int]:
        """Stage 2: Classify each extracted activity and populate compliance flags."""

        def _call(retry_feedback: str | None) -> ClassificationResult:
            raw_result = self._llm.generate_structured(
                system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
                user_prompt=build_classification_user_prompt(
                    classification_input,
                    retry_feedback=retry_feedback,
                ),
                response_model=ClassificationResult,
                temperature=0.1,
            )
            return validate_classification_coverage(
                classification_input.analysis,
                raw_result,
            )

        return self._run_with_single_retry(
            stage_name="Activity Classification",
            fn=_call,
        )

    def run(self, process_input: ProcessInput) -> FlowGuardRun:
        """Execute Stage 1 and Stage 2 and assemble a complete FlowGuardRun."""
        analysis, attempts_1, warnings = self.analyze_process(process_input)
        classification_input = ClassificationInput(
            process_text=process_input.process_text,
            analysis=analysis,
        )
        classification, attempts_2 = self.classify_activities(classification_input)

        metadata = RunMetadata(
            run_id=uuid.uuid4().hex[:12],
            provider=self._llm.provider_name,
            model=self._llm.model_name,
            attempts_stage_1=attempts_1,
            attempts_stage_2=attempts_2,
        )
        return FlowGuardRun.build(
            metadata=metadata,
            process_input=process_input,
            analysis=analysis,
            classification=classification,
            warnings=warnings,
        )
