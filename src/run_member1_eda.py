"""Executable pipeline for Member 1: Dataset Understanding, Data Audit & EDA.

Generates verified audit tables in outputs/tables/ and 6 publication-ready
visualizations in outputs/figures/ without modifying data/raw/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from scipy import stats

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from audit_utils import (
    CHRONOLOGICAL_MONTHS,
    build_numeric_distribution_audit,
    build_schema_audit,
    compute_categorical_summary,
    compute_revenue_comparison_table,
    load_raw_dataset,
    plot_fig1_target_and_audit,
    plot_fig2_numerical_distributions,
    plot_fig3_categorical_profiles,
    plot_fig4_correlations_and_collinearity,
    plot_fig5_pagevalues_and_product_depth,
    plot_fig6_visitortype_characteristics,
    run_data_quality_checks,
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    raw_csv = root / "data" / "raw" / "online_shoppers_intention.csv"
    tables_dir = root / "outputs" / "tables"
    figs_dir = root / "outputs" / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataset(raw_csv)

    # 1. Schema & Distribution Audits
    schema_df = build_schema_audit(df)
    num_audit_df = build_numeric_distribution_audit(df)
    quality_report = run_data_quality_checks(df)
    rev_comp_df = compute_revenue_comparison_table(df)

    # Categorical summaries
    visitor_summary = compute_categorical_summary(df, "VisitorType")
    month_summary = compute_categorical_summary(df, "Month", order=CHRONOLOGICAL_MONTHS)
    weekend_summary = compute_categorical_summary(df, "Weekend")
    special_summary = compute_categorical_summary(
        df, "SpecialDay", order=sorted(df["SpecialDay"].unique())
    )
    traffic_summary = compute_categorical_summary(df, "TrafficType")

    # Chi-square test on VisitorType vs Revenue
    chi2_vt, p_vt, dof_vt, _ = stats.chi2_contingency(
        pd.crosstab(df["VisitorType"], df["Revenue"])
    )
    quality_report["chi2_visitortype_vs_revenue"] = {
        "chi2": round(float(chi2_vt), 3),
        "dof": int(dof_vt),
        "p_value": float(p_vt),
    }

    # Save structured audit outputs
    schema_df.to_csv(tables_dir / "schema_audit.csv", index=False)
    num_audit_df.to_csv(tables_dir / "numeric_distribution_audit.csv", index=False)
    rev_comp_df.to_csv(tables_dir / "revenue_metric_comparison.csv", index=False)
    visitor_summary.to_csv(tables_dir / "visitortype_summary.csv", index=False)
    month_summary.to_csv(tables_dir / "month_summary.csv", index=False)
    weekend_summary.to_csv(tables_dir / "weekend_summary.csv", index=False)
    special_summary.to_csv(tables_dir / "specialday_summary.csv", index=False)
    traffic_summary.to_csv(tables_dir / "traffictype_summary.csv", index=False)

    with open(tables_dir / "data_quality_report.json", "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    # 2. Generate the 6 EDA Figures
    plot_fig1_target_and_audit(df, num_audit_df, figs_dir / "fig1_target_and_data_quality_audit.png")
    plot_fig2_numerical_distributions(df, figs_dir / "fig2_numerical_distributions.png")
    plot_fig3_categorical_profiles(df, figs_dir / "fig3_categorical_and_coded_features.png")
    plot_fig4_correlations_and_collinearity(df, figs_dir / "fig4_correlations_and_collinearity.png")
    plot_fig5_pagevalues_and_product_depth(df, figs_dir / "fig5_pagevalues_and_browsing_depth.png")
    plot_fig6_visitortype_characteristics(df, figs_dir / "fig6_visitortype_session_characteristics.png")

    print("Audit tables saved to:", tables_dir)
    print("EDA figures saved to:", figs_dir)
    print("\nKey Data Quality Summary:")
    print(json.dumps(quality_report, indent=2))


if __name__ == "__main__":
    main()
