"""Standalone evaluation script for FlowGuard AI Phase 1 against data/gold/."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from core.analyzer import AnalysisPipelineError, FlowGuardAnalyzer
from core.config import AppSettings
from core.metrics import evaluate_predictions
from core.storage import list_runs, load_gold_samples, load_run, save_run
from llm.base import LLMConfigurationError
from llm.factory import create_llm_client
from schemas.process import ProcessInput
from schemas.run import FlowGuardRun


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _match_saved_runs(gold_samples, runs_dir: Path) -> dict[str, FlowGuardRun]:
    """Match newest saved runs in `runs_dir` to gold samples by process text or title."""
    runs = [load_run(path) for path in list_runs(runs_dir)]
    matched: dict[str, FlowGuardRun] = {}

    for sample in gold_samples:
        sample_norm_text = _normalize_text(sample.process_text)
        sample_norm_title = _normalize_text(sample.title)
        for run in runs:
            if (
                _normalize_text(run.input.process_text) == sample_norm_text
                or _normalize_text(run.input.title) == sample_norm_title
            ):
                matched[sample.sample_id] = run
                break
    return matched


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate FlowGuard AI Phase 1 outputs against data/gold/."
    )
    parser.add_argument(
        "--gold-dir",
        type=Path,
        default=None,
        help="Path to gold JSON directory (default: data/gold).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=None,
        help="Path to saved run JSON files (default: data/runs).",
    )
    parser.add_argument(
        "--run-live",
        action="store_true",
        help="Call the configured LLM API on all gold samples instead of reading saved runs.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Activity name similarity threshold in [0, 1] (default: 0.5).",
    )
    args = parser.parse_args()

    settings = AppSettings.from_env()
    gold_dir = args.gold_dir or settings.gold_dir
    runs_dir = args.runs_dir or settings.runs_dir

    gold_samples = load_gold_samples(gold_dir)
    if not gold_samples:
        print(f"No gold files found in {gold_dir}.")
        return 1

    predictions: dict[str, FlowGuardRun] = {}

    if args.run_live:
        try:
            llm_client = create_llm_client(settings)
        except LLMConfigurationError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2

        analyzer = FlowGuardAnalyzer(llm_client)
        for sample in gold_samples:
            print(f"Running live analysis for '{sample.sample_id}'...")
            try:
                run = analyzer.run(
                    ProcessInput(
                        title=sample.title,
                        domain=sample.domain,
                        process_text=sample.process_text,
                    )
                )
                save_run(run, runs_dir)
                predictions[sample.sample_id] = run
            except AnalysisPipelineError as exc:
                print(f"  FAILED '{sample.sample_id}': {exc}", file=sys.stderr)
    else:
        predictions = _match_saved_runs(gold_samples, runs_dir)

    report = evaluate_predictions(
        gold_samples,
        predictions,
        similarity_threshold=args.threshold,
    )

    print("\n=== FlowGuard AI Phase 1 Gold Evaluation ===")
    print(f"Gold files total     : {report.total_gold_files}")
    print(f"Gold files unverified: {report.unverified_gold_files}")
    print(f"Gold files verified  : {report.verified_gold_files}")
    print(f"Samples evaluated    : {report.evaluated_samples}")

    if report.unverified_gold_files > 0:
        print(
            "NOTE: One or more gold files are still marked 'unverified'. "
            "Review and update `status` to 'verified' in data/gold/*.json."
        )

    if report.evaluated_samples == 0:
        print(
            "\nNo matching saved runs found in data/runs/. "
            "Run the sample processes in Streamlit or pass --run-live with a valid .env API key."
        )
        return 0

    print(f"\nMacro Activity Precision : {report.macro_precision:.2%}")
    print(f"Macro Activity Recall    : {report.macro_recall:.2%}")
    print(f"Macro Activity F1        : {report.macro_f1:.2%}")
    print(f"Classification Accuracy  : {report.overall_classification_accuracy:.2%}")

    print("\nPer-Sample Breakdown:")
    for sample_ev in report.samples:
        print(
            f"- {sample_ev.sample_id} [{sample_ev.status.value}]: "
            f"matched={sample_ev.matched_count}/{sample_ev.gold_count} "
            f"(pred={sample_ev.predicted_count}), "
            f"P={sample_ev.precision:.2%}, R={sample_ev.recall:.2%}, "
            f"ClsAcc={sample_ev.classification_accuracy:.2%}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
