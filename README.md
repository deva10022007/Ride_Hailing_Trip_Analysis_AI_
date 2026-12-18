# Ride-Hailing Trip Analyzer (AI-50)

**Generative AI Mini-Project 50** | T.I.M.E. Placement Training Programme  
**Tech Stack:** Streamlit · Groq API · Pandas · Plotly

---

## 1. Problem & Dataset Source

### Problem Statement
Ride-hailing operations analysts need to rapidly diagnose **demand peaks**, **fare-per-km patterns**, **cancellation hotspots**, and **low-rating service issues** from raw trip logs without manually building pivot tables or risking distorted metrics from GPS glitches and extreme surge outliers.

This application lets analysts upload a trip CSV, automatically enforces the **Critical AI Rule** (excluding `distance_km <= 0` and `fare_per_km > 3x median` before analysis), computes all statistics strictly with **pandas**, visualizes an interactive **Hour × Zone demand heatmap** and **fare-per-km charts**, and generates a grounded **AI Operations Brief**, **driver allocation plan**, and **follow-up Q&A** via the **Groq API**.

### Dataset Source
- **File:** `data/trips.csv` (360 rows, exceeding the 300-row minimum)
- **Source:** 100% synthetic dataset generated specifically for AI-50 (zero real, personal, or confidential rider/driver data).
- **Schema:** `trip_id`, `pickup_zone`, `drop_zone`, `start_time`, `distance_km`, `fare`, `rating`, `cancelled`
- **Deliberate Test Cases Embedded:**
  - 8 trips with `distance_km == 0` (GPS glitches / zero-distance cancellations)
  - 7 trips with `fare_per_km > 3x median`
  - Cancelled trips with a non-zero fare (cancellation fee edge case)
  - Late-night trips starting between `23:50` and `23:58` (midnight-crossing edge case)

---

## 2. AI Workflow & Prompts

1. **Upload & Validate (`app.py`, `analytics.py`):** Loads CSV via `st.file_uploader` (or bundled `data/trips.csv`), previews with `st.dataframe`, and validates all 8 required columns.
2. **Critical AI Rule — Outlier Exclusion (`analytics.py`):**
   - Excludes rows where `distance_km <= 0` (prevents division-by-zero).
   - Computes median `fare_per_km` across valid completed trips and excludes rows where `fare_per_km > 3 * median`.
   - Displays exact excluded counts, exclusion reasons, and an inspectable table of excluded rows.
3. **Pandas-Only Aggregation (`analytics.py`):** Computes all KPIs, Hour × Zone demand pivot, Zone summary, Hourly summary, and Top 15 peak zone-hour slots strictly in pandas — **never by the LLM**.
4. **Compact Grounded Prompts (`prompts/`):** Only the serialized summary tables (never raw CSV rows) are passed to the Groq API:
   - `prompts/operations_brief_v1.txt` — Initial baseline brief prompt.
   - `prompts/operations_brief_v2.txt` — Active production prompt with strict numerical grounding, mandatory outlier audit section, and Responsible AI guardrails.
   - `prompts/driver_allocation.txt` — Zone-by-hour fleet reallocation table prompt.
   - `prompts/followup_qa.txt` — Follow-up Q&A prompt restricted strictly to computed tables.
5. **Output & Export (`app.py`):** Interactive Plotly Hour × Zone heatmap, Fare-per-km charts, and one-click Markdown brief download (`ride_hailing_operations_brief.md`).

---

## 3. Model Name Used

- **Default Model:** `llama-3.3-70b-versatile` (via Groq API)
- **Optional UI Selectors:** `llama-3.1-8b-instant`, `mixtral-8x7b-32768`
- **API Key Handling:** Loaded exclusively from `st.secrets["GROQ_API_KEY"]` or `GROQ_API_KEY` environment variable (`.env` locally). No keys are hardcoded or committed.

---

## 4. Test Results (Pass / Fail)

All 12 automated & edge-case tests in `tests/test_analyzer.py` were executed and recorded in [`test-log.md`](test-log.md):

- **Result:** **12 PASS / 0 FAIL**
- **Verified Edge Cases:**
  - Empty CSV & missing required columns (graceful UI error)
  - `distance_km == 0` and `fare_per_km > 3x median` outlier exclusion & reporting
  - Cancelled trip with a fare (included in cancellation rate, excluded from completed fare/km averages)
  - Trip crossing midnight (`23:55` start time cleanly bucketed into Hour `23`)
  - Prompt payload hygiene (zero raw `trip_id` rows sent to Groq)

Run tests locally:
```bash
python tests/test_analyzer.py
```

---

## 5. Improvement & Re-Test

- **Prompt Change:** Upgraded `prompts/operations_brief_v1.txt` -> `prompts/operations_brief_v2.txt` by adding a required `## Data Hygiene & Outlier Audit` section, strict exact-number citation rules, and an explicit non-profiling Responsible AI guardrail.
- **Honest Re-Test Verdict:** **Helped significantly.** `v2` eliminated vague rounding, guaranteed the outlier exclusion count appeared in every brief, and produced a scannable executive Markdown report. The only minor trade-off is slightly higher length (~320–400 words vs ~180 words in `v1`). Full comparison is in [`test-log.md`](test-log.md).

---

## 6. Responsible AI Checks

- **No Individual Profiling:** Dataset contains zero rider/driver IDs or PII; prompts explicitly forbid profiling individuals and restrict analysis to aggregate zone/hour metrics.
- **No Real/Confidential Data:** `data/trips.csv` is 100% synthetic.
- **3 Brief Figures Verified by Hand (on `data/trips.csv`):**
  1. **Outlier Exclusion Count:** `360` raw rows -> `8` excluded for `distance_km <= 0` + `7` excluded for `fare_per_km > 62.73 INR/km` (`3 × 20.91` median) = **`15` excluded (`4.17%`)**, leaving **`345` clean trips**.
  2. **Overall Cancellation Rate:** `37` cancelled clean trips / `345` clean trips = **`10.72%`** (highest zone: `Tech Park` at `12 / 46 = 26.09%`).
  3. **Low-Rating Share (`rating <= 2`):** `37` low-rated trips / `308` rated trips = **`12.01%`** (highest zone: `IT Corridor` at `32.08%`, peaking at `62.50%` at `18:00`).

---

## 7. Live App Link & Deployment Guide

- **Live Streamlit Community Cloud App:** `https://<your-app-name>.streamlit.app` *(update this URL immediately after deploying on Streamlit Community Cloud)*

### Local Setup
```bash
git clone https://github.com/<your-username>/ride-hailing-trip-analyzer.git
cd ride-hailing-trip-analyzer
pip install -r requirements.txt
cp .env.example .env
# Add your GROQ_API_KEY in .env
streamlit run app.py
```

### Deploy to Streamlit Community Cloud
1. Push this repository to GitHub (ensure `.env` is NOT committed).
2. Go to [share.streamlit.io](https://share.streamlit.io) -> **New app**.
3. Select your repository, branch (`main`), and main file path (`app.py`).
4. Open **Advanced settings -> Secrets** and add:
   ```toml
   GROQ_API_KEY = "gsk_your_actual_groq_api_key"
   ```
5. Click **Deploy** and verify the app runs end-to-end on `data/trips.csv`.
6. Paste your live `.streamlit.app` URL into Section 7 of this `README.md` and commit.
