# FlowGuard AI — Phase 1

Phase 1 of **FlowGuard AI**, a final-year project that transforms a plain-English business process into a structured process analysis and activity classification (with compliance pre-screening flags) as the foundation for future n8n workflow generation and compliance checking.

## Scope (Phase 1)

Implemented in Phase 1:
- **Streamlit UI**: plain-English text input, sample process loader (`data/gold/`), tabbed results view, saved run browser, and JSON download.
- **Process Analysis**: extracts activities (with stable `ACT-###` IDs), actors, operational context, decision points, and dependencies.
- **Activity Classification**: labels each activity `AI`, `HUMAN`, or `AUTOMATION` with a short `reason`, `needs_review`, `personal_data`, and `affects_individual`.
- **Reliability Rules**:
  - Pydantic schemas for all module inputs and outputs.
  - Verbatim `source_quote` verification in code (flags unverified quotes).
  - Dependency ID validation against extracted activity IDs.
  - Single automatic retry on invalid LLM output before surfacing a clear error.
  - Deterministic rule in code: any activity with `label == "AI"` and `affects_individual == True` always gets `needs_review = True`.
- **Local JSON Persistence**: saves every run under `data/runs/`.
- **Gold Dataset & Evaluation Script**: 5 draft sample processes in `data/gold/` (marked `"unverified"` for manual review) and `evaluate.py` to compute activity precision/recall and classification accuracy.

Marked as **Planned** (not built in Phase 1):
- Workflow Builder
- n8n Generator
- Compliance Engine
- Evaluation UI Dashboard

## Project Structure

```text
flowguard-ai/
├── app.py                  # Streamlit entrypoint
├── evaluate.py             # Standalone gold evaluation script
├── requirements.txt
├── .env.example
├── schemas/                # Pydantic input/output schemas
├── llm/                    # Swappable LLM client interface & Gemini client
├── core/                   # Config, prompts, validators, analyzer, storage, metrics
├── ui/                     # Streamlit interface
├── data/
│   ├── gold/               # 5 draft gold samples (status: "unverified")
│   └── runs/               # Saved JSON run outputs
└── tests/                  # Pytest suite using a mocked LLM
```

## Setup

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Configure `.env` from `.env.example`:
   ```powershell
   Copy-Item .env.example .env
   ```
   Set `LLM_API_KEY` (a free-tier key from [Google AI Studio](https://aistudio.google.com/)) and `LLM_MODEL` (default: `gemini-3.8-flash` per current Gemini API docs).

## Running the App

```powershell
streamlit run app.py
```

## Running Tests (Mocked LLM)

```powershell
pytest -v
```

## Running Evaluation Script

Evaluate saved runs in `data/runs/` against `data/gold/`:
```powershell
python evaluate.py
```

Or evaluate live against the configured LLM API:
```powershell
python evaluate.py --run-live
```
