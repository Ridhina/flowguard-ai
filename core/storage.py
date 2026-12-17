"""Local JSON storage for Phase 1 runs and gold evaluation samples."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from schemas.gold import GoldSample
from schemas.run import FlowGuardRun


def save_run(run: FlowGuardRun, runs_dir: Path) -> Path:
    """Persist a FlowGuardRun as a local JSON file and return its path."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    filename = f"run_{timestamp}_{run.metadata.run_id}.json"
    target = runs_dir / filename

    updated = run.model_copy(update={"saved_path": str(target)})
    target.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
    return target


def list_runs(runs_dir: Path) -> list[Path]:
    """List saved local JSON runs, newest first."""
    if not runs_dir.exists():
        return []
    files = [p for p in runs_dir.glob("run_*.json") if p.is_file()]
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def load_run(path: Path) -> FlowGuardRun:
    """Load and validate a persisted FlowGuardRun from JSON."""
    raw = path.read_text(encoding="utf-8")
    return FlowGuardRun.model_validate_json(raw)


def load_gold_samples(gold_dir: Path) -> list[GoldSample]:
    """Load all gold sample JSON files from `gold_dir`, sorted by sample_id."""
    if not gold_dir.exists():
        return []
    samples: list[GoldSample] = []
    for path in sorted(gold_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        samples.append(GoldSample.model_validate(data))
    return sorted(samples, key=lambda s: s.sample_id)
