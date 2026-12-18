"""
analytics.py
Core pandas-based validation, outlier exclusion (Critical AI Rule),
and statistical aggregation for the Ride-Hailing Trip Analyzer (AI-50).

All counts, totals, averages, and filters are computed strictly with pandas.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

REQUIRED_COLUMNS: List[str] = [
    "trip_id",
    "pickup_zone",
    "drop_zone",
    "start_time",
    "distance_km",
    "fare",
    "rating",
    "cancelled",
]


@dataclass
class AnalysisResult:
    """Container for cleaned data, outlier audit, and computed summary tables."""

    raw_row_count: int
    clean_df: pd.DataFrame
    excluded_df: pd.DataFrame
    outlier_summary: Dict[str, object]
    kpis: Dict[str, object]
    hour_zone_pivot: pd.DataFrame
    zone_summary: pd.DataFrame
    hour_summary: pd.DataFrame
    peak_slots: pd.DataFrame
    cancelled_with_fare_count: int
    midnight_edge_count: int


def validate_dataframe(df: pd.DataFrame) -> Tuple[bool, str]:
    """Validate that the uploaded DataFrame is non-empty and has all required columns."""
    if df is None or df.empty:
        return False, "The uploaded CSV file is empty. Please upload a dataset with trip records."

    # Normalize column names by stripping whitespace
    cols = [str(c).strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in cols]
    if missing:
        return (
            False,
            f"Missing required column(s): {', '.join(missing)}. "
            f"Required columns are: {', '.join(REQUIRED_COLUMNS)}.",
        )
    return True, ""


def _normalize_cancelled(series: pd.Series) -> pd.Series:
    """Normalize cancelled column values to 'Yes' or 'No'."""
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(lambda x: "Yes" if x in {"yes", "y", "true", "1"} else "No")
    )


def analyze_trips(raw_df: pd.DataFrame, low_rating_threshold: float = 2.0) -> AnalysisResult:
    """
    Validate, apply the Critical AI Rule (exclude distance <= 0 and fare_per_km > 3x median),
    and compute all operational metrics using pandas.
    """
    is_valid, err_msg = validate_dataframe(raw_df)
    if not is_valid:
        raise ValueError(err_msg)

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    raw_row_count = len(df)

    # Parse types safely
    df["distance_km"] = pd.to_numeric(df["distance_km"], errors="coerce")
    df["fare"] = pd.to_numeric(df["fare"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["start_time_dt"] = pd.to_datetime(df["start_time"], errors="coerce")
    df["cancelled"] = _normalize_cancelled(df["cancelled"])
    df["pickup_zone"] = df["pickup_zone"].astype(str).str.strip()
    df["drop_zone"] = df["drop_zone"].astype(str).str.strip()

    # Track invalid/unparseable timestamp or missing fare rows separately if any exist
    invalid_time_mask = df["start_time_dt"].isna() | df["fare"].isna()

    # CRITICAL AI RULE Step 1: Exclude distance == 0 (or <= 0 / missing)
    zero_dist_mask = (~invalid_time_mask) & (df["distance_km"].isna() | (df["distance_km"] <= 0))

    # Compute fare_per_km only on rows with valid positive distance
    valid_pos_mask = (~invalid_time_mask) & (~zero_dist_mask)
    df["fare_per_km"] = np.nan
    df.loc[valid_pos_mask, "fare_per_km"] = (
        df.loc[valid_pos_mask, "fare"] / df.loc[valid_pos_mask, "distance_km"]
    )

    # CRITICAL AI RULE Step 2: Compute median fare_per_km across valid positive-distance trips
    # Note: Completed trips (fare > 0) represent true fare/km distribution; if all trips have fare == 0, fallback safely.
    completed_pos_fpk = df.loc[valid_pos_mask & (df["cancelled"] == "No"), "fare_per_km"].dropna()
    if len(completed_pos_fpk) > 0:
        median_fpk = float(completed_pos_fpk.median())
    else:
        all_pos_fpk = df.loc[valid_pos_mask, "fare_per_km"].dropna()
        median_fpk = float(all_pos_fpk.median()) if len(all_pos_fpk) > 0 else 0.0

    fpk_threshold = round(3.0 * median_fpk, 2)
    high_fpk_mask = valid_pos_mask & (df["fare_per_km"] > (3.0 * median_fpk)) if median_fpk > 0 else pd.Series(False, index=df.index)

    # Tag exclusion reasons
    exclusion_reason = pd.Series("", index=df.index)
    exclusion_reason.loc[invalid_time_mask] = "Invalid timestamp or missing fare"
    exclusion_reason.loc[zero_dist_mask] = "Distance <= 0 km"
    exclusion_reason.loc[high_fpk_mask] = f"Fare/km > 3x median ({fpk_threshold:.2f} INR/km)"

    excluded_mask = invalid_time_mask | zero_dist_mask | high_fpk_mask
    excluded_df = df.loc[excluded_mask].copy()
    excluded_df["exclusion_reason"] = exclusion_reason.loc[excluded_mask]

    clean_df = df.loc[~excluded_mask].copy()
    if clean_df.empty:
        raise ValueError(
            "All rows were excluded as outliers or invalid records. "
            "Please check distance_km, fare, and start_time values."
        )

    # Extract start hour (0-23). Midnight-crossing trips (e.g., 23:55) are cleanly bucketed by start hour (23).
    clean_df["hour"] = clean_df["start_time_dt"].dt.hour
    clean_df["is_cancelled"] = clean_df["cancelled"] == "Yes"
    clean_df["is_low_rating"] = clean_df["rating"].notna() & (clean_df["rating"] <= low_rating_threshold)

    # Edge-case diagnostics
    cancelled_with_fare_count = int(((clean_df["is_cancelled"]) & (clean_df["fare"] > 0)).sum())
    midnight_edge_count = int(
        ((clean_df["start_time_dt"].dt.hour == 23) & (clean_df["start_time_dt"].dt.minute >= 45)).sum()
    )

    # Outlier audit summary
    zero_dist_count = int(zero_dist_mask.sum())
    high_fpk_count = int(high_fpk_mask.sum())
    invalid_count = int(invalid_time_mask.sum())
    total_excluded = int(excluded_mask.sum())

    outlier_summary = {
        "raw_rows": raw_row_count,
        "clean_rows": len(clean_df),
        "total_excluded": total_excluded,
        "excluded_pct": round((total_excluded / raw_row_count) * 100, 2),
        "excluded_zero_distance": zero_dist_count,
        "excluded_high_fare_per_km": high_fpk_count,
        "excluded_invalid": invalid_count,
        "median_fare_per_km": round(median_fpk, 2),
        "fare_per_km_threshold_3x": fpk_threshold,
    }

    # Overall KPIs (strictly pandas)
    completed_df = clean_df[~clean_df["is_cancelled"]]
    rated_df = clean_df[clean_df["rating"].notna()]

    total_clean = len(clean_df)
    cancelled_count = int(clean_df["is_cancelled"].sum())
    cancellation_rate = round((cancelled_count / total_clean) * 100, 2) if total_clean > 0 else 0.0

    low_rating_count = int(clean_df["is_low_rating"].sum())
    rated_count = len(rated_df)
    low_rating_share = round((low_rating_count / rated_count) * 100, 2) if rated_count > 0 else 0.0
    avg_rating = round(float(rated_df["rating"].mean()), 2) if rated_count > 0 else 0.0

    avg_fare_per_km = round(float(completed_df["fare_per_km"].mean()), 2) if len(completed_df) > 0 else 0.0
    median_clean_fpk = round(float(completed_df["fare_per_km"].median()), 2) if len(completed_df) > 0 else 0.0
    avg_fare = round(float(completed_df["fare"].mean()), 2) if len(completed_df) > 0 else 0.0
    total_revenue = round(float(completed_df["fare"].sum()), 2) if len(completed_df) > 0 else 0.0

    # Hour x Zone demand heatmap pivot (rows=pickup_zone, cols=hour 0..23)
    hour_zone_pivot = (
        clean_df.pivot_table(
            index="pickup_zone",
            columns="hour",
            values="trip_id",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(columns=range(24), fill_value=0)
    )

    # Zone summary table
    zone_rows = []
    for zone, grp in clean_df.groupby("pickup_zone"):
        comp = grp[~grp["is_cancelled"]]
        rated = grp[grp["rating"].notna()]
        zone_rows.append({
            "pickup_zone": zone,
            "total_trips": int(len(grp)),
            "completed_trips": int(len(comp)),
            "cancelled_trips": int(grp["is_cancelled"].sum()),
            "cancellation_rate_pct": round((grp["is_cancelled"].sum() / len(grp)) * 100, 2),
            "avg_fare_inr": round(float(comp["fare"].mean()), 2) if len(comp) > 0 else 0.0,
            "avg_fare_per_km": round(float(comp["fare_per_km"].mean()), 2) if len(comp) > 0 else 0.0,
            "avg_rating": round(float(rated["rating"].mean()), 2) if len(rated) > 0 else np.nan,
            "low_rating_share_pct": round((grp["is_low_rating"].sum() / len(rated)) * 100, 2) if len(rated) > 0 else 0.0,
        })
    zone_summary = pd.DataFrame(zone_rows).sort_values("total_trips", ascending=False).reset_index(drop=True)

    # Hour summary table
    hour_rows = []
    for hr, grp in clean_df.groupby("hour"):
        comp = grp[~grp["is_cancelled"]]
        rated = grp[grp["rating"].notna()]
        hour_rows.append({
            "hour": int(hr),
            "total_trips": int(len(grp)),
            "completed_trips": int(len(comp)),
            "cancelled_trips": int(grp["is_cancelled"].sum()),
            "cancellation_rate_pct": round((grp["is_cancelled"].sum() / len(grp)) * 100, 2),
            "avg_fare_per_km": round(float(comp["fare_per_km"].mean()), 2) if len(comp) > 0 else 0.0,
            "avg_rating": round(float(rated["rating"].mean()), 2) if len(rated) > 0 else np.nan,
            "low_rating_share_pct": round((grp["is_low_rating"].sum() / len(rated)) * 100, 2) if len(rated) > 0 else 0.0,
        })
    hour_summary = pd.DataFrame(hour_rows).sort_values("hour").reset_index(drop=True)

    # Top peak (pickup_zone, hour) demand & issue slots
    slot_rows = []
    for (zone, hr), grp in clean_df.groupby(["pickup_zone", "hour"]):
        comp = grp[~grp["is_cancelled"]]
        rated = grp[grp["rating"].notna()]
        slot_rows.append({
            "pickup_zone": zone,
            "hour": int(hr),
            "trips": int(len(grp)),
            "cancelled_trips": int(grp["is_cancelled"].sum()),
            "cancellation_rate_pct": round((grp["is_cancelled"].sum() / len(grp)) * 100, 2),
            "avg_fare_per_km": round(float(comp["fare_per_km"].mean()), 2) if len(comp) > 0 else 0.0,
            "low_rating_share_pct": round((grp["is_low_rating"].sum() / len(rated)) * 100, 2) if len(rated) > 0 else 0.0,
        })
    peak_slots = (
        pd.DataFrame(slot_rows)
        .sort_values(["trips", "cancellation_rate_pct"], ascending=[False, False])
        .head(15)
        .reset_index(drop=True)
    )

    peak_hour_row = hour_summary.loc[hour_summary["total_trips"].idxmax()]
    peak_zone_row = zone_summary.iloc[0]

    kpis = {
        "total_clean_trips": total_clean,
        "completed_trips": int(len(completed_df)),
        "cancelled_trips": cancelled_count,
        "cancellation_rate_pct": cancellation_rate,
        "avg_fare_inr": avg_fare,
        "avg_fare_per_km": avg_fare_per_km,
        "median_fare_per_km_clean": median_clean_fpk,
        "total_completed_revenue_inr": total_revenue,
        "rated_trips": rated_count,
        "avg_rating": avg_rating,
        "low_rating_count": low_rating_count,
        "low_rating_share_pct": low_rating_share,
        "low_rating_threshold": low_rating_threshold,
        "peak_hour": int(peak_hour_row["hour"]),
        "peak_hour_trips": int(peak_hour_row["total_trips"]),
        "peak_zone": str(peak_zone_row["pickup_zone"]),
        "peak_zone_trips": int(peak_zone_row["total_trips"]),
    }

    return AnalysisResult(
        raw_row_count=raw_row_count,
        clean_df=clean_df,
        excluded_df=excluded_df,
        outlier_summary=outlier_summary,
        kpis=kpis,
        hour_zone_pivot=hour_zone_pivot,
        zone_summary=zone_summary,
        hour_summary=hour_summary,
        peak_slots=peak_slots,
        cancelled_with_fare_count=cancelled_with_fare_count,
        midnight_edge_count=midnight_edge_count,
    )


def format_computed_tables_for_prompt(res: AnalysisResult) -> str:
    """
    Serialize ONLY the computed summary tables (never raw CSV rows)
    into compact markdown text for Groq API prompts.
    """
    sections = [
        "### 1. Outlier Exclusion Audit (Critical AI Rule)",
        f"- Raw uploaded rows: {res.outlier_summary['raw_rows']}",
        f"- Total excluded rows: {res.outlier_summary['total_excluded']} ({res.outlier_summary['excluded_pct']}%)",
        f"  - Excluded for distance <= 0 km: {res.outlier_summary['excluded_zero_distance']}",
        f"  - Excluded for fare/km > 3x median ({res.outlier_summary['fare_per_km_threshold_3x']} INR/km, median={res.outlier_summary['median_fare_per_km']} INR/km): {res.outlier_summary['excluded_high_fare_per_km']}",
        f"  - Excluded for invalid timestamp/fare: {res.outlier_summary['excluded_invalid']}",
        f"- Clean rows analyzed: {res.outlier_summary['clean_rows']}",
        f"- Edge cases noted in clean data: {res.cancelled_with_fare_count} cancelled trips with fare > 0; {res.midnight_edge_count} late-night trips starting >= 23:45 (bucketed by start hour 23).",
        "",
        "### 2. Overall KPIs (Clean Trips)",
        f"- Clean trips: {res.kpis['total_clean_trips']} (Completed: {res.kpis['completed_trips']}, Cancelled: {res.kpis['cancelled_trips']})",
        f"- Cancellation rate: {res.kpis['cancellation_rate_pct']}%",
        f"- Average fare (completed): INR {res.kpis['avg_fare_inr']}",
        f"- Average fare per km (completed): INR {res.kpis['avg_fare_per_km']}/km (Median: INR {res.kpis['median_fare_per_km_clean']}/km)",
        f"- Total completed revenue: INR {res.kpis['total_completed_revenue_inr']}",
        f"- Average rider rating: {res.kpis['avg_rating']} / 5.0 (across {res.kpis['rated_trips']} rated trips)",
        f"- Low-rating share (rating <= {res.kpis['low_rating_threshold']}): {res.kpis['low_rating_share_pct']}% ({res.kpis['low_rating_count']} trips)",
        f"- Peak hour: {res.kpis['peak_hour']:02d}:00 ({res.kpis['peak_hour_trips']} trips)",
        f"- Peak pickup zone: {res.kpis['peak_zone']} ({res.kpis['peak_zone_trips']} trips)",
        "",
        "### 3. Zone Summary Table",
        res.zone_summary.to_markdown(index=False),
        "",
        "### 4. Hourly Summary Table",
        res.hour_summary.to_markdown(index=False),
        "",
        "### 5. Top 15 Peak (Zone x Hour) Demand & Risk Slots",
        res.peak_slots.to_markdown(index=False),
    ]
    return "\n".join(sections)
