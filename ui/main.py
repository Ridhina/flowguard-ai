"""Streamlit UI for FlowGuard AI (Phase 1: Process Analysis & Classification)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st
from pydantic import ValidationError

from core.analyzer import AnalysisPipelineError, FlowGuardAnalyzer
from core.config import AppSettings
from core.storage import list_runs, load_gold_samples, load_run, save_run
from llm.base import LLMConfigurationError
from llm.factory import create_llm_client
from schemas.classification import ActivityLabel
from schemas.gold import GoldSample
from schemas.process import ProcessInput
from schemas.run import FlowGuardRun

PLANNED_MODULES = [
    ("Workflow Builder", "Planned", "Interactive node-graph editor and step sequencing."),
    ("n8n Generator", "Planned", "Export validated workflows into importable n8n JSON."),
    ("Compliance Engine", "Planned", "EU AI Act / GDPR policy evaluation and risk scoring."),
    ("Evaluation Suite", "Planned", "Automated UI dashboard for gold benchmark tracking."),
]


def _load_samples_map(gold_dir: Path) -> dict[str, GoldSample]:
    samples = load_gold_samples(gold_dir)
    return {f"{s.title} ({s.domain})": s for s in samples}


def _render_sidebar(settings: AppSettings) -> None:
    st.sidebar.title("FlowGuard AI")
    st.sidebar.caption("Phase 1: Process Analysis & Classification")

    st.sidebar.subheader("LLM Configuration")
    key_present = bool(
        settings.llm_api_key and settings.llm_api_key != "your-gemini-api-key-here"
    )
    st.sidebar.markdown(f"- **Provider:** `{settings.llm_provider}`")
    st.sidebar.markdown(f"- **Model:** `{settings.llm_model}`")
    st.sidebar.markdown(
        f"- **API Key:** {'Configured' if key_present else 'Missing (set LLM_API_KEY in .env)'}"
    )

    st.sidebar.divider()
    st.sidebar.subheader("Project Roadmap")
    for name, status, desc in PLANNED_MODULES:
        st.sidebar.markdown(f"- **{name}** — `{status}`  \n  <small>{desc}</small>", unsafe_allow_html=True)

    st.sidebar.divider()
    st.sidebar.subheader("Saved Local Runs")
    saved_files = list_runs(settings.runs_dir)
    if not saved_files:
        st.sidebar.caption("No saved runs yet in `data/runs/`.")
        return

    labels = [p.name for p in saved_files[:15]]
    selected_name = st.sidebar.selectbox(
        "Load a previous run",
        options=["-- Select saved run --", *labels],
        key="saved_run_selector",
    )
    if selected_name != "-- Select saved run --" and st.sidebar.button("Load Selected Run"):
        target = settings.runs_dir / selected_name
        try:
            st.session_state["current_run"] = load_run(target)
            st.sidebar.success(f"Loaded `{selected_name}`")
        except Exception as exc:
            st.sidebar.error(f"Could not load run: {exc}")


def _render_results(run: FlowGuardRun) -> None:
    st.divider()
    st.subheader(f"Results: {run.input.title}")

    if run.saved_path:
        st.caption(f"Saved locally to `{run.saved_path}` | Run ID: `{run.metadata.run_id}` | Model: `{run.metadata.provider}/{run.metadata.model}`")

    if run.warnings:
        st.warning(
            "Verification warnings detected:\n\n"
            + "\n".join(f"- {w}" for w in run.warnings)
        )

    total = len(run.activities_merged)
    ai_count = sum(1 for a in run.activities_merged if a.label == ActivityLabel.AI)
    human_count = sum(1 for a in run.activities_merged if a.label == ActivityLabel.HUMAN)
    auto_count = sum(1 for a in run.activities_merged if a.label == ActivityLabel.AUTOMATION)
    review_count = sum(1 for a in run.activities_merged if a.needs_review)
    unverified_quotes = sum(1 for a in run.activities_merged if not a.quote_verified)

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Activities", total)
    c2.metric("AI", ai_count)
    c3.metric("HUMAN", human_count)
    c4.metric("AUTOMATION", auto_count)
    c5.metric("Needs Review", review_count)
    c6.metric("Unverified Quotes", unverified_quotes)

    tab_cls, tab_ctx, tab_json, tab_planned = st.tabs(
        [
            "Activities & Classification",
            "Actors, Context & Decisions",
            "JSON Output & Download",
            "Planned Modules",
        ]
    )

    with tab_cls:
        table_rows = [
            {
                "ID": a.id,
                "Activity": a.name,
                "Actor": a.actor,
                "Label": a.label.value,
                "Depends On": ", ".join(a.depends_on) if a.depends_on else "-",
                "Personal Data": a.personal_data,
                "Affects Individual": a.affects_individual,
                "Needs Review": a.needs_review,
                "Quote Verified": a.quote_verified,
            }
            for a in run.activities_merged
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        st.markdown("#### Activity Details")
        for act in run.activities_merged:
            quote_badge = "Verified" if act.quote_verified else "UNVERIFIED QUOTE"
            review_badge = " | NEEDS REVIEW" if act.needs_review else ""
            header = f"{act.id}: {act.name} [{act.label.value}{review_badge}] — Quote: {quote_badge}"
            with st.expander(header, expanded=(not act.quote_verified or act.needs_review)):
                st.markdown(f"**Actor:** {act.actor}")
                st.markdown(f"**Description:** {act.description}")
                st.markdown(f"**Classification Reason:** {act.reason}")
                st.markdown(
                    f"**Dependencies:** {', '.join(act.depends_on) if act.depends_on else 'None'}"
                )
                st.markdown(
                    f"**Compliance Flags:** `personal_data={act.personal_data}` | "
                    f"`affects_individual={act.affects_individual}` | "
                    f"`needs_review={act.needs_review}`"
                )
                if act.review_reasons:
                    st.markdown("**Review Reasons:**")
                    for rr in act.review_reasons:
                        st.markdown(f"- {rr}")
                st.markdown(f"**Source Quote:** `\"{act.source_quote}\"`")
                if not act.quote_verified:
                    st.error("Warning: `source_quote` was not found verbatim in the input text.")

    with tab_ctx:
        st.markdown("#### Process Summary")
        st.write(run.analysis.process_summary)

        ctx = run.analysis.context
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Operational Context")
            st.markdown(f"- **Domain:** {ctx.domain}")
            st.markdown(f"- **Trigger:** {ctx.trigger}")
            st.markdown(f"- **Outcome:** {ctx.outcome}")
            st.markdown(
                f"- **Systems Mentioned:** {', '.join(ctx.systems_mentioned) if ctx.systems_mentioned else 'None'}"
            )
            if ctx.assumptions:
                st.markdown("- **Assumptions:**")
                for item in ctx.assumptions:
                    st.markdown(f"  - {item}")

        with col_b:
            st.markdown("#### Actors")
            if run.analysis.actors:
                st.dataframe(
                    [
                        {
                            "ID": actor.id,
                            "Name": actor.name,
                            "Type": actor.role_type,
                            "Description": actor.description,
                        }
                        for actor in run.analysis.actors
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No explicit actors extracted.")

        st.markdown("#### Decision Points")
        if run.analysis.decision_points:
            for dp in run.analysis.decision_points:
                q_status = "Verified" if dp.quote_verified else "UNVERIFIED QUOTE"
                with st.expander(f"{dp.id}: {dp.question} ({q_status})"):
                    st.markdown(f"**Linked Activity:** `{dp.activity_id or 'None'}`")
                    st.markdown(f"**Source Quote:** `\"{dp.source_quote}\"`")
                    if dp.branches:
                        st.markdown("**Branches:**")
                        for br in dp.branches:
                            st.markdown(
                                f"- Condition: *{br.condition}* -> Next Activity: `{br.next_activity_id or 'End / Unspecified'}`"
                            )
        else:
            st.info("No decision points extracted.")

    with tab_json:
        json_str = run.model_dump_json(indent=2)
        st.download_button(
            label="Download Run JSON",
            data=json_str,
            file_name=f"flowguard_{run.metadata.run_id}.json",
            mime="application/json",
        )
        st.code(json_str, language="json")

    with tab_planned:
        st.info("These modules are intentionally excluded from Phase 1 and will be implemented in later phases.")
        cols = st.columns(2)
        for idx, (name, status, desc) in enumerate(PLANNED_MODULES):
            with cols[idx % 2]:
                st.markdown(f"### {name} (`{status}`)")
                st.write(desc)


def render_app() -> None:
    """Main Streamlit entry function."""
    st.set_page_config(
        page_title="FlowGuard AI — Phase 1",
        page_icon="🛡️",
        layout="wide",
    )

    settings = AppSettings.from_env()
    _render_sidebar(settings)

    st.title("FlowGuard AI — Process Analysis & Classification")
    st.caption(
        "Phase 1: Parse a plain-English business process into structured activities, actors, "
        "context, decision points, dependencies, and AI/HUMAN/AUTOMATION classifications."
    )

    samples_map = _load_samples_map(settings.gold_dir)

    if "process_title" not in st.session_state:
        st.session_state["process_title"] = ""
    if "process_domain" not in st.session_state:
        st.session_state["process_domain"] = ""
    if "process_text" not in st.session_state:
        st.session_state["process_text"] = ""

    col_sample, col_btn = st.columns([4, 1])
    with col_sample:
        selected_sample_label = st.selectbox(
            "Sample Processes (from data/gold/)",
            options=["-- Custom Process --", *samples_map.keys()],
        )
    with col_btn:
        st.write("")
        st.write("")
        if st.button("Load Sample", use_container_width=True):
            if selected_sample_label in samples_map:
                sample = samples_map[selected_sample_label]
                st.session_state["process_title"] = sample.title
                st.session_state["process_domain"] = sample.domain
                st.session_state["process_text"] = sample.process_text
                st.rerun()

    col_title, col_domain = st.columns([2, 1])
    with col_title:
        title = st.text_input(
            "Process Title",
            key="process_title",
            placeholder="e.g., HR Employee Leave Request",
        )
    with col_domain:
        domain = st.text_input(
            "Domain (optional)",
            key="process_domain",
            placeholder="e.g., Human Resources",
        )

    process_text = st.text_area(
        "Plain-English Business Process Description",
        key="process_text",
        height=180,
        placeholder="Describe your business process step by step in plain English...",
    )

    if st.button("Analyze & Classify Process", type="primary"):
        try:
            process_input = ProcessInput(
                title=title.strip() or "Untitled Business Process",
                domain=domain.strip() or None,
                process_text=process_text,
            )
        except ValidationError as exc:
            st.error(f"Invalid input: {exc}")
            return

        with st.spinner("Running Stage 1 (Process Analysis) and Stage 2 (Classification)..."):
            try:
                llm_client = create_llm_client(settings)
                analyzer = FlowGuardAnalyzer(llm_client)
                run = analyzer.run(process_input)
                saved_path = save_run(run, settings.runs_dir)
                run = run.model_copy(update={"saved_path": str(saved_path)})
                st.session_state["current_run"] = run
                st.success(f"Analysis complete and saved to `{saved_path}`.")
            except (LLMConfigurationError, AnalysisPipelineError) as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(f"Unexpected error during analysis: {exc}")

    current_run: FlowGuardRun | None = st.session_state.get("current_run")
    if current_run is not None:
        _render_results(current_run)
