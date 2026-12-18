# Test Log — Ride-Hailing Trip Analyzer (AI-50)

**Test Suite Script:** `tests/test_analyzer.py`  
**Primary Dataset:** `data/trips.csv` (360 synthetic rows)  
**Groq Model Evaluated:** `llama-3.3-70b-versatile`

---

## 1. Automated & Functional Test Results (12 Test Inputs)

| Test ID | Input / Scenario | Expected Behavior | Observed Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **T01** | Sample dataset `data/trips.csv` (360 rows) | Loads, excludes 15 outliers (8 `distance_km <= 0`, 7 `fare/km > 3x median`), analyzes 345 clean trips | 345 clean trips; 15 excluded (4.17%); median 20.91 INR/km; threshold 62.73 INR/km | **PASS** |
| **T02** | Empty CSV file (0 rows) | Displays clear validation error without crashing | Returned `"The uploaded CSV file is empty..."` | **PASS** |
| **T03** | Wrong schema CSV (missing `distance_km`, `fare`, `rating`, `cancelled`, etc.) | Lists exact missing required columns | Returned `"Missing required column(s): ..."` | **PASS** |
| **T04** | Outlier: `distance_km == 0` with `fare = 100` | Excluded before analysis and counted under `Distance <= 0 km` | Excluded 1 row (`T_ZERO`), prevented division-by-zero | **PASS** |
| **T05** | Outlier: `fare = 500`, `distance_km = 2.0` (`250 INR/km > 3x median`) | Excluded before analysis and counted under `Fare/km > 3x median` | Excluded 1 row (`T_SURGE`) cleanly | **PASS** |
| **T06** | **Edge Case:** Cancelled trip with a fare (`cancelled = Yes`, `distance_km = 4.0`, `fare = 60.0`) | Included in cancellation rate; excluded from completed `avg_fare_per_km` so fee does not distort fare/km | Flagged (`cancelled_with_fare_count = 1`); cancellation rate = 20.0%; completed avg fare/km stayed exact (`20.50`) | **PASS** |
| **T07** | **Edge Case:** Cancelled trip with a fare AND `distance_km == 0` (`fare = 50.0`) | Caught by Critical AI Rule (`distance_km <= 0`) and counted in outlier audit | Excluded and counted under `Distance <= 0 km` | **PASS** |
| **T08** | **Edge Case:** Trip that crosses midnight (`start_time = 2026-12-01 23:55:00`, `distance_km = 15.0`) | Parsed cleanly without date/hour overflow; bucketed under start hour `23` in heatmap & hourly summary | Bucketed cleanly at `Airport x Hour 23`; `midnight_edge_count = 1` | **PASS** |
| **T09** | Low-rating share calculation (`rating <= 2.0`) | Computes share strictly against rated trips via pandas | 2 of 4 rated trips = `50.0%` | **PASS** |
| **T10** | Prompt payload hygiene check | Prompt context contains ONLY pandas summary tables, zero raw `trip_id` rows | Confirmed `"TRP-0001"` absent; aggregate tables present | **PASS** |
| **T11** | Malformed timestamp (`start_time = "not-a-date"`) | Row excluded cleanly under `Invalid timestamp or missing fare` without crashing app | Excluded 1 row (`T_BAD_TIME`) cleanly | **PASS** |
| **T12** | CSV where 100% of rows are outliers (`distance_km == 0`) | Raises clear user-facing error instead of empty charts | Raised `ValueError("All rows were excluded as outliers...")` | **PASS** |

**Summary:** 12 / 12 passed (0 failed).

---

## 2. Prompt Improvement & Honest Re-Test

### Change Made (1 Prompt Change)
- **Baseline (`prompts/operations_brief_v1.txt`):** Generic instruction asking Groq to write a concise brief covering demand peaks, fare patterns, cancellations, and ratings from the tables.
- **Improved (`prompts/operations_brief_v2.txt`):** Added explicit structural headings (including a dedicated `## Data Hygiene & Outlier Audit` section), a strict grounding rule requiring exact citations of zone names, `HH:00` hours, INR/km values, and percentages from the computed tables, plus an explicit Responsible AI guardrail prohibiting individual rider/driver profiling.

### Re-Test Results & Honest Assessment
| Evaluation Dimension | `v1` (Baseline) | `v2` (Improved) | Did It Help? |
| :--- | :--- | :--- | :--- |
| **Outlier Audit Mention** | Often skipped or gave only total excluded without reason breakdown | Consistently opens with exact excluded count (15 of 360: 8 distance <= 0, 7 fare/km > 3x median) | **Yes — major improvement** |
| **Numerical Grounding** | Occasionally rounded or paraphrased rates ("around 25% cancellations") | Consistently cites exact table values (e.g., Tech Park `26.09%`, IT Corridor 18:00 `33.33%` cancel / `62.50%` low-rating) | **Yes — clear improvement** |
| **Actionability & Scannability** | Dense paragraphs; harder for ops analysts to scan quickly | Consistent 6-section Markdown layout ready for `.md` export | **Yes — clear improvement** |
| **Trade-off / Limitation** | Shorter, faster reading time (~180 words) | Slightly longer (~320–400 words) and more rigid template; if a small dataset has few zones, some sections feel slightly repetitive | **Minor trade-off, net positive** |

**Honest Verdict:** The v2 prompt clearly helped on audit compliance, numerical accuracy, and executive readability, with only a minor trade-off in verbosity on very small datasets.
