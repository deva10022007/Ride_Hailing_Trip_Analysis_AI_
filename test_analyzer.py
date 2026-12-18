"""
tests/test_analyzer.py
Automated verification suite for Ride-Hailing Trip Analyzer (AI-50).
Covers schema validation, Critical AI Rule outlier exclusion, edge cases,
and prompt payload hygiene.
"""

import os
import sys
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analytics import analyze_trips, format_computed_tables_for_prompt, validate_dataframe


def _base_rows():
    return [
        {"trip_id": "T1", "pickup_zone": "Airport", "drop_zone": "Downtown", "start_time": "2026-12-01 08:15:00", "distance_km": 10.0, "fare": 200.0, "rating": 5, "cancelled": "No"},
        {"trip_id": "T2", "pickup_zone": "Downtown", "drop_zone": "Suburbs", "start_time": "2026-12-01 09:30:00", "distance_km": 10.0, "fare": 210.0, "rating": 4, "cancelled": "No"},
        {"trip_id": "T3", "pickup_zone": "IT Corridor", "drop_zone": "Tech Park", "start_time": "2026-12-01 18:10:00", "distance_km": 10.0, "fare": 220.0, "rating": 2, "cancelled": "No"},
        {"trip_id": "T4", "pickup_zone": "Suburbs", "drop_zone": "Airport", "start_time": "2026-12-01 18:45:00", "distance_km": 10.0, "fare": 190.0, "rating": 1, "cancelled": "No"},
    ]


def run_all_tests():
    results = []

    # T01: Sample dataset >= 300 rows & end-to-end analysis
    df_sample = pd.read_csv(os.path.join(ROOT, "data", "trips.csv"))
    res = analyze_trips(df_sample)
    assert len(df_sample) == 360
    assert res.outlier_summary["total_excluded"] == 15
    assert res.outlier_summary["excluded_zero_distance"] == 8
    assert res.outlier_summary["excluded_high_fare_per_km"] == 7
    assert res.outlier_summary["clean_rows"] == 345
    results.append(("T01", "Sample CSV (360 rows) end-to-end & outlier exclusion", "PASS"))

    # T02: Empty CSV rejected cleanly
    ok, msg = validate_dataframe(pd.DataFrame())
    assert not ok and "empty" in msg.lower()
    results.append(("T02", "Empty CSV validation error", "PASS"))

    # T03: Missing required columns rejected cleanly
    bad_df = pd.DataFrame([{"trip_id": "T1", "pickup_zone": "Airport"}])
    ok, msg = validate_dataframe(bad_df)
    assert not ok and "missing required column" in msg.lower()
    results.append(("T03", "Missing required columns validation error", "PASS"))

    # T04: Distance == 0 outlier excluded and counted
    rows = _base_rows() + [
        {"trip_id": "T_ZERO", "pickup_zone": "Airport", "drop_zone": "Airport", "start_time": "2026-12-01 10:00:00", "distance_km": 0.0, "fare": 100.0, "rating": 3, "cancelled": "No"}
    ]
    r4 = analyze_trips(pd.DataFrame(rows))
    assert r4.outlier_summary["excluded_zero_distance"] == 1
    assert "T_ZERO" not in r4.clean_df["trip_id"].values
    results.append(("T04", "Distance == 0 outlier excluded & counted", "PASS"))

    # T05: Fare/km > 3x median outlier excluded and counted
    rows = _base_rows() + [
        {"trip_id": "T_SURGE", "pickup_zone": "Airport", "drop_zone": "Downtown", "start_time": "2026-12-01 22:00:00", "distance_km": 2.0, "fare": 500.0, "rating": 1, "cancelled": "No"}
    ]
    r5 = analyze_trips(pd.DataFrame(rows))
    assert r5.outlier_summary["excluded_high_fare_per_km"] == 1
    assert "T_SURGE" not in r5.clean_df["trip_id"].values
    results.append(("T05", "Fare/km > 3x median outlier excluded & counted", "PASS"))

    # T06: Edge case — Cancelled trip with a fare (distance > 0)
    rows = _base_rows() + [
        {"trip_id": "T_CANCEL_FEE", "pickup_zone": "IT Corridor", "drop_zone": "Suburbs", "start_time": "2026-12-01 18:20:00", "distance_km": 4.0, "fare": 60.0, "rating": None, "cancelled": "Yes"}
    ]
    r6 = analyze_trips(pd.DataFrame(rows))
    assert r6.cancelled_with_fare_count == 1
    assert r6.kpis["cancelled_trips"] == 1
    assert r6.kpis["cancellation_rate_pct"] == 20.0
    # Completed avg fare/km must remain unaffected by cancelled fee
    assert r6.kpis["avg_fare_per_km"] == 20.5
    results.append(("T06", "Edge case: Cancelled trip with a fare (distance > 0)", "PASS"))

    # T07: Edge case — Cancelled trip with fare & distance == 0
    rows = _base_rows() + [
        {"trip_id": "T_CANCEL_ZERO", "pickup_zone": "Downtown", "drop_zone": "Downtown", "start_time": "2026-12-01 19:00:00", "distance_km": 0.0, "fare": 50.0, "rating": None, "cancelled": "Yes"}
    ]
    r7 = analyze_trips(pd.DataFrame(rows))
    assert r7.outlier_summary["excluded_zero_distance"] == 1
    results.append(("T07", "Edge case: Cancelled trip with fare & distance == 0", "PASS"))

    # T08: Edge case — Trip that crosses midnight (start_time 23:55)
    rows = _base_rows() + [
        {"trip_id": "T_MIDNIGHT", "pickup_zone": "Airport", "drop_zone": "Suburbs", "start_time": "2026-12-01 23:55:00", "distance_km": 15.0, "fare": 315.0, "rating": 5, "cancelled": "No"}
    ]
    r8 = analyze_trips(pd.DataFrame(rows))
    assert r8.midnight_edge_count == 1
    assert int(r8.hour_zone_pivot.loc["Airport", 23]) == 1
    results.append(("T08", "Edge case: Midnight-crossing trip (23:55 start)", "PASS"))

    # T09: Low-rating share calculation accuracy
    r9 = analyze_trips(pd.DataFrame(_base_rows()), low_rating_threshold=2.0)
    assert r9.kpis["low_rating_count"] == 2
    assert r9.kpis["low_rating_share_pct"] == 50.0
    results.append(("T09", "Low-rating share calculation accuracy", "PASS"))

    # T10: Prompt payload contains ONLY computed tables (no raw trip_ids)
    prompt_tables = format_computed_tables_for_prompt(res)
    assert "TRP-0001" not in prompt_tables
    assert "IT Corridor" in prompt_tables
    assert "345" in prompt_tables
    results.append(("T10", "Prompt payload excludes raw CSV rows (computed tables only)", "PASS"))

    # T11: Invalid timestamp row excluded cleanly instead of crashing
    rows = _base_rows() + [
        {"trip_id": "T_BAD_TIME", "pickup_zone": "Airport", "drop_zone": "Downtown", "start_time": "not-a-date", "distance_km": 5.0, "fare": 100.0, "rating": 4, "cancelled": "No"}
    ]
    r11 = analyze_trips(pd.DataFrame(rows))
    assert r11.outlier_summary["excluded_invalid"] == 1
    results.append(("T11", "Invalid timestamp row handled gracefully", "PASS"))

    # T12: All-outliers CSV raises clear ValueError
    only_outliers = pd.DataFrame([
        {"trip_id": "T_O1", "pickup_zone": "Airport", "drop_zone": "Airport", "start_time": "2026-12-01 10:00:00", "distance_km": 0.0, "fare": 50.0, "rating": None, "cancelled": "Yes"}
    ])
    raised = False
    try:
        analyze_trips(only_outliers)
    except ValueError:
        raised = True
    assert raised
    results.append(("T12", "All-outliers CSV raises clear error", "PASS"))

    for tid, desc, status in results:
        print(f"[{status}] {tid}: {desc}")
    print(f"\nTotal: {len(results)} passed, 0 failed.")


if __name__ == "__main__":
    run_all_tests()
