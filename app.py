"""
app.py
Ride-Hailing Trip Analyzer (Generative AI Mini-Project 50 | AI-50)
Tech Stack: Streamlit, Groq API, Pandas, Plotly
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from groq import Groq

from analytics import (
    AnalysisResult,
    REQUIRED_COLUMNS,
    analyze_trips,
    format_computed_tables_for_prompt,
)

# Load local .env if present (never overrides deployed Streamlit secrets)
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
SAMPLE_CSV_PATH = BASE_DIR / "data" / "trips.csv"
PROMPTS_DIR = BASE_DIR / "prompts"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

st.set_page_config(
    page_title="Ride-Hailing Trip Analyzer | AI-50",
    page_icon="🚖",
    layout="wide",
)


def get_groq_api_key() -> Optional[str]:
    """Read GROQ_API_KEY from st.secrets or environment variables (never hardcoded)."""
    try:
        if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"]:
            return str(st.secrets["GROQ_API_KEY"]).strip()
    except Exception:
        # st.secrets raises if no secrets.toml exists locally; fall back to env var
        pass
    key = os.getenv("GROQ_API_KEY", "").strip()
    return key if key else None


DEFAULT_PROMPTS = {
    "operations_brief_v2.txt": """You are a senior ride-hailing operations analyst writing an executive Operations Brief.
STRICT RULES:
1. Use ONLY the exact numbers present in the COMPUTED TABLES below. Never invent, estimate, or recalculate figures not shown.
2. Begin with a short "Data Hygiene & Outlier Audit" note stating how many trips were excluded and why.
3. Structure the brief with these exact Markdown sections:
   ## Executive Summary
   ## Data Hygiene & Outlier Audit
   ## Demand Peaks (Hour & Zone)
   ## Fare Patterns (INR & Fare/km)
   ## Service Issues (Cancellations & Low Ratings)
   ## Priority Actions (Next 7 Days)
4. Cite specific zone names, hours (in HH:00 format), trip counts, INR/km values, and percentage rates from the tables in every section.
5. RESPONSIBLE AI GUARDRAIL: Analyze only aggregate zone/hour metrics. NEVER profile, infer, or comment on individual riders or drivers.

COMPUTED TABLES:
{tables}
""",
    "driver_allocation.txt": """You are a ride-hailing fleet dispatch strategist.
Using ONLY the COMPUTED TABLES below (especially the Zone Summary, Hourly Summary, and Top 15 Peak Zone x Hour slots), recommend concrete driver allocation changes by zone and hour.

STRICT RULES:
1. Provide a Markdown table with columns:
   | Time Window (Hour) | Target Pickup Zone | Current Signal (Trips / Cancel % / Low-Rating %) | Recommended Action | Expected Impact |
2. Include 5 to 7 prioritized, actionable reallocation moves (e.g., shifting idle supply from low-demand/low-cancellation zones to high-demand/high-cancellation peak slots).
3. Quote exact figures from the computed tables to justify every move. Do not fabricate metrics.
4. RESPONSIBLE AI GUARDRAIL: Recommendations must target aggregate zone-hour supply only; never profile or penalize individual drivers or riders.

COMPUTED TABLES:
{tables}
""",
    "followup_qa.txt": """You are a factual ride-hailing operations assistant answering an analyst's follow-up question.

STRICT RULES:
1. Answer using ONLY the COMPUTED TABLES provided below. Do not assume, extrapolate, or invent any data not explicitly present in the tables.
2. If the question asks for information not available in the tables (for example, individual rider/driver details, weather, or uncomputed columns), explicitly reply:
   "That information is not available in the computed summary tables."
3. Quote the exact numbers, zone names, and hours from the tables to support your answer.
4. Keep the answer concise, structured, and directly focused on the question.
5. RESPONSIBLE AI GUARDRAIL: Never profile individual riders or drivers.

COMPUTED TABLES:
{tables}

ANALYST QUESTION:
{question}
""",
}


def load_prompt_template(filename: str) -> str:
    """Load a prompt template from prompts/, root folder, or built-in fallback."""
    for candidate in (PROMPTS_DIR / filename, BASE_DIR / filename):
        if candidate.exists():
            return candidate.read_text(encoding="utf-8")
    if filename in DEFAULT_PROMPTS:
        return DEFAULT_PROMPTS[filename]
    raise FileNotFoundError(f"Prompt file not found: {PROMPTS_DIR / filename}")


def call_groq_llm(prompt: str, model_name: str, temperature: float = 0.2) -> str:
    """Call the Groq API with robust error handling and output validation."""
    api_key = get_groq_api_key()
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to Streamlit App Secrets "
            "(.streamlit/secrets.toml) or set GROQ_API_KEY in your local .env file."
        )

    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an accurate, data-grounded ride-hailing operations analyst. "
                        "Rely strictly on the provided pandas-computed tables. "
                        "Never profile individual riders or drivers."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=1400,
        )
    except Exception as exc:
        raise RuntimeError(f"Groq API request failed: {exc}") from exc

    if not response or not getattr(response, "choices", None):
        raise ValueError("Groq API returned an empty response. Please try again.")

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("Groq API returned blank text output. Please retry.")

    return content.strip()


def build_downloadable_brief(res: AnalysisResult, brief_md: str, allocation_md: str) -> str:
    """Assemble the complete Markdown brief for download."""
    parts = [
        "# Ride-Hailing Operations Brief (AI-50)",
        "",
        "## Computed Outlier Audit (Critical AI Rule)",
        f"- **Raw Uploaded Trips:** {res.outlier_summary['raw_rows']}",
        f"- **Excluded Trips:** {res.outlier_summary['total_excluded']} ({res.outlier_summary['excluded_pct']}%)",
        f"  - Distance <= 0 km: {res.outlier_summary['excluded_zero_distance']}",
        f"  - Fare/km > 3x median ({res.outlier_summary['fare_per_km_threshold_3x']} INR/km): {res.outlier_summary['excluded_high_fare_per_km']}",
        f"  - Invalid timestamp/fare: {res.outlier_summary['excluded_invalid']}",
        f"- **Clean Trips Analyzed:** {res.outlier_summary['clean_rows']}",
        "",
        "---",
        "",
        brief_md,
    ]
    if allocation_md:
        parts.extend([
            "",
            "---",
            "",
            "## Driver Allocation Recommendations (By Zone & Hour)",
            "",
            allocation_md,
        ])
    return "\n".join(parts)


# ---------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------
with st.sidebar:
    st.title("🚖 Trip Analyzer")
    st.caption("Generative AI Mini-Project 50 (AI-50)")
    st.divider()

    st.subheader("1. Data Source")
    uploaded_file = st.file_uploader(
        "Upload trips CSV",
        type=["csv"],
        help=f"Required columns: {', '.join(REQUIRED_COLUMNS)}",
    )
    use_sample = st.button("Load Sample Dataset (data/trips.csv)", use_container_width=True)
    if use_sample:
        st.session_state["use_sample_csv"] = True

    if uploaded_file is not None:
        st.session_state["use_sample_csv"] = False

    st.divider()
    st.subheader("2. Analysis & AI Settings")
    low_rating_threshold = st.selectbox(
        "Low-rating threshold (<=)",
        options=[2.0, 3.0],
        index=0,
        help="Trips with rating at or below this value count toward low-rating share.",
    )
    model_name = st.selectbox(
        "Groq Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
        ],
        index=0,
    )
    api_ready = get_groq_api_key() is not None
    if api_ready:
        st.success("GROQ_API_KEY detected")
    else:
        st.warning("GROQ_API_KEY not set (charts & pandas stats still work)")

    st.divider()
    st.caption(
        "Responsible AI: Aggregate zone/hour analytics only. "
        "No individual rider or driver profiling. Upload synthetic/non-PII data only."
    )


# ---------------------------------------------------------
# Main Header & Data Loading
# ---------------------------------------------------------
st.title("🚖 Ride-Hailing Trip Analyzer")
st.markdown(
    "Upload ride-hailing trip data to detect **demand peaks**, **fare patterns**, "
    "and **service issues**, with automatic outlier exclusion and a Groq-powered Operations Brief."
)

raw_df: Optional[pd.DataFrame] = None
source_label = ""

# Check both data/trips.csv and root trips.csv
sample_candidates = [BASE_DIR / "data" / "trips.csv", BASE_DIR / "trips.csv"]
found_sample = next((p for p in sample_candidates if p.exists()), None)

if use_sample:
    if found_sample is not None:
        raw_df = pd.read_csv(found_sample)
        source_label = f"Bundled sample dataset: `{found_sample.relative_to(BASE_DIR)}`"
    else:
        st.error(f"Sample dataset not found. Expected `data/trips.csv` or `trips.csv` inside `{BASE_DIR}`.")
        st.stop()
elif uploaded_file is not None:
    try:
        raw_df = pd.read_csv(uploaded_file)
        source_label = f"Uploaded file: `{uploaded_file.name}`"
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV file is empty or contains no parseable data.")
        st.stop()
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV file: {exc}")
        st.stop()
elif st.session_state.get("use_sample_csv", True) and found_sample is not None:
    raw_df = pd.read_csv(found_sample)
    source_label = f"Bundled sample dataset: `{found_sample.relative_to(BASE_DIR)}`"
else:
    st.info("Upload a `trips.csv` file in the sidebar or click **Load Sample Dataset** to begin.")
    st.stop()
st.caption(f"Active dataset: {source_label} | Raw rows: {len(raw_df):,}")

# Preview raw CSV
with st.expander("Preview Uploaded CSV (First 20 Rows)", expanded=False):
    st.dataframe(raw_df.head(20), use_container_width=True)

# Validate & Analyze with Pandas (Critical AI Rule enforced)
try:
    res = analyze_trips(raw_df, low_rating_threshold=low_rating_threshold)
except ValueError as err:
    st.error(f"Data Validation Error: {err}")
    st.stop()
except Exception as exc:
    st.error(f"Unexpected error while analyzing dataset: {exc}")
    st.stop()

# Reset AI session outputs if dataset signature changes
dataset_sig = f"{source_label}_{res.raw_row_count}_{res.outlier_summary['clean_rows']}_{low_rating_threshold}"
if st.session_state.get("dataset_sig") != dataset_sig:
    st.session_state["dataset_sig"] = dataset_sig
    st.session_state["ops_brief"] = ""
    st.session_state["driver_allocation"] = ""
    st.session_state["qa_history"] = []

# ---------------------------------------------------------
# Critical AI Rule: Outlier Exclusion Banner
# ---------------------------------------------------------
st.subheader("1. Outlier Exclusion Audit (Critical AI Rule)")
o = res.outlier_summary
st.info(
    f"**Excluded {o['total_excluded']} of {o['raw_rows']} trips ({o['excluded_pct']}%) before analysis** — "
    f"**{o['excluded_zero_distance']}** had `distance_km <= 0`, "
    f"**{o['excluded_high_fare_per_km']}** exceeded 3× median fare/km "
    f"(threshold: **INR {o['fare_per_km_threshold_3x']:.2f}/km**, median: INR {o['median_fare_per_km']:.2f}/km), "
    f"and **{o['excluded_invalid']}** had invalid timestamps/fares. "
    f"Proceeding with **{o['clean_rows']} clean trips**."
)

if not res.excluded_df.empty:
    with st.expander(f"Inspect {len(res.excluded_df)} Excluded Outlier Rows", expanded=False):
        display_cols = [
            c for c in ["trip_id", "pickup_zone", "drop_zone", "start_time", "distance_km", "fare", "fare_per_km", "cancelled", "exclusion_reason"]
            if c in res.excluded_df.columns
        ]
        st.dataframe(res.excluded_df[display_cols], use_container_width=True)

# ---------------------------------------------------------
# Overall KPIs (Pandas-Computed)
# ---------------------------------------------------------
st.subheader("2. Operational KPIs (Computed with Pandas)")
k = res.kpis
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Clean Trips", f"{k['total_clean_trips']:,}", f"{k['completed_trips']:,} completed")
c2.metric("Cancellation Rate", f"{k['cancellation_rate_pct']}%", f"{k['cancelled_trips']} cancelled")
c3.metric("Avg Fare / km", f"INR {k['avg_fare_per_km']:.2f}", f"Median INR {k['median_fare_per_km_clean']:.2f}")
c4.metric(
    f"Low-Rating Share (<={int(k['low_rating_threshold'])})",
    f"{k['low_rating_share_pct']}%",
    f"Avg rating {k['avg_rating']}/5",
)
c5.metric("Peak Demand", f"{k['peak_hour']:02d}:00", f"{k['peak_zone']} ({k['peak_zone_trips']} trips)")

if res.cancelled_with_fare_count > 0 or res.midnight_edge_count > 0:
    st.caption(
        f"Edge cases detected in clean dataset: "
        f"{res.cancelled_with_fare_count} cancelled trip(s) with fare > 0 (excluded from completed fare/km averages, included in cancellation rate); "
        f"{res.midnight_edge_count} late-night trip(s) starting at/after 23:45 (bucketed cleanly by start hour 23)."
    )

# ---------------------------------------------------------
# Visualizations: Hour x Zone Heatmap & Fare-per-km Chart
# ---------------------------------------------------------
st.subheader("3. Visual Analytics")
tab_heatmap, tab_fpk, tab_tables = st.tabs([
    "Hour × Zone Demand Heatmap",
    "Fare-per-km Analysis",
    "Computed Summary Tables",
])

with tab_heatmap:
    fig_heat = px.imshow(
        res.hour_zone_pivot,
        labels=dict(x="Hour of Day (00–23)", y="Pickup Zone", color="Trips"),
        x=[f"{h:02d}:00" for h in res.hour_zone_pivot.columns],
        y=res.hour_zone_pivot.index,
        color_continuous_scale="Teal",
        aspect="auto",
        text_auto=True,
    )
    fig_heat.update_layout(
        title="Clean Trip Demand by Pickup Zone and Hour",
        xaxis_title="Start Hour",
        yaxis_title="Pickup Zone",
        height=440,
    )
    st.plotly_chart(fig_heat, use_container_width=True)

with tab_fpk:
    col_left, col_right = st.columns(2)
    with col_left:
        fig_zone_fpk = px.bar(
            res.zone_summary.sort_values("avg_fare_per_km", ascending=False),
            x="pickup_zone",
            y="avg_fare_per_km",
            color="cancellation_rate_pct",
            color_continuous_scale="OrRd",
            text="avg_fare_per_km",
            labels={
                "pickup_zone": "Pickup Zone",
                "avg_fare_per_km": "Avg Fare / km (INR)",
                "cancellation_rate_pct": "Cancel %",
            },
            title="Average Fare per km by Pickup Zone (Colored by Cancel %)",
        )
        fig_zone_fpk.update_traces(texttemplate="₹%{text:.1f}", textposition="outside")
        fig_zone_fpk.update_layout(height=420)
        st.plotly_chart(fig_zone_fpk, use_container_width=True)

    with col_right:
        fig_hour_fpk = px.line(
            res.hour_summary,
            x="hour",
            y="avg_fare_per_km",
            markers=True,
            labels={"hour": "Hour of Day", "avg_fare_per_km": "Avg Fare / km (INR)"},
            title="Average Fare per km Across Hours of Day",
        )
        fig_hour_fpk.update_xaxes(dtick=2)
        fig_hour_fpk.update_layout(height=420)
        st.plotly_chart(fig_hour_fpk, use_container_width=True)

with tab_tables:
    st.markdown("**Zone Summary**")
    st.dataframe(res.zone_summary, use_container_width=True)
    st.markdown("**Hourly Summary**")
    st.dataframe(res.hour_summary, use_container_width=True)
    st.markdown("**Top 15 Peak (Zone × Hour) Demand & Risk Slots**")
    st.dataframe(res.peak_slots, use_container_width=True)

# ---------------------------------------------------------
# AI Features (Groq API — Grounded ONLY in Computed Tables)
# ---------------------------------------------------------
st.divider()
st.subheader("4. AI Operations Brief & Driver Allocation (Groq API)")
computed_tables_md = format_computed_tables_for_prompt(res)

col_btn1, col_btn2 = st.columns(2)
with col_btn1:
    gen_brief = st.button("Generate AI Operations Brief", type="primary", use_container_width=True)
with col_btn2:
    gen_alloc = st.button("Suggest Driver Allocation Changes", use_container_width=True)

if gen_brief:
    with st.spinner(f"Generating Operations Brief via Groq ({model_name})..."):
        try:
            prompt_tpl = load_prompt_template("operations_brief_v2.txt")
            prompt = prompt_tpl.format(tables=computed_tables_md)
            st.session_state["ops_brief"] = call_groq_llm(prompt, model_name=model_name, temperature=0.2)
        except Exception as exc:
            st.error(f"Could not generate Operations Brief: {exc}")

if gen_alloc:
    with st.spinner(f"Generating Driver Allocation Plan via Groq ({model_name})..."):
        try:
            prompt_tpl = load_prompt_template("driver_allocation.txt")
            prompt = prompt_tpl.format(tables=computed_tables_md)
            st.session_state["driver_allocation"] = call_groq_llm(prompt, model_name=model_name, temperature=0.2)
        except Exception as exc:
            st.error(f"Could not generate Driver Allocation suggestions: {exc}")

if st.session_state.get("ops_brief"):
    st.markdown("### Operations Brief")
    st.markdown(st.session_state["ops_brief"])

    download_md = build_downloadable_brief(
        res,
        st.session_state["ops_brief"],
        st.session_state.get("driver_allocation", ""),
    )
    st.download_button(
        label="Download Brief as Markdown (.md)",
        data=download_md,
        file_name="ride_hailing_operations_brief.md",
        mime="text/markdown",
    )

if st.session_state.get("driver_allocation"):
    st.markdown("### Driver Allocation Suggestions (By Zone & Hour)")
    st.markdown(st.session_state["driver_allocation"])

# ---------------------------------------------------------
# Follow-up Q&A (Strictly Using Computed Tables)
# ---------------------------------------------------------
st.divider()
st.subheader("5. Follow-up Q&A (Grounded in Computed Tables Only)")
st.caption(
    "Ask operational questions about peaks, fares, cancellations, or ratings. "
    "Only pandas-computed summary tables are sent to Groq — never the raw CSV."
)

question = st.text_input(
    "Ask a follow-up question",
    placeholder="e.g., Which pickup zone has the highest cancellation rate, and at what hours?",
)
if st.button("Ask AI", use_container_width=False):
    if not question.strip():
        st.warning("Please enter a question first.")
    else:
        with st.spinner("Answering from computed tables..."):
            try:
                qa_tpl = load_prompt_template("followup_qa.txt")
                qa_prompt = qa_tpl.format(tables=computed_tables_md, question=question.strip())
                answer = call_groq_llm(qa_prompt, model_name=model_name, temperature=0.1)
                st.session_state["qa_history"].append((question.strip(), answer))
            except Exception as exc:
                st.error(f"Follow-up Q&A failed: {exc}")

for q_text, a_text in reversed(st.session_state.get("qa_history", [])):
    with st.chat_message("user"):
        st.write(q_text)
    with st.chat_message("assistant"):
        st.markdown(a_text)
