"""Reusable data audit, statistical testing, and EDA visualization utilities for Project 6 (Member 1).

All functions read the raw dataset without mutating it in-place so shared raw data
remains unmodified pending Member 3's preprocessing pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

# Canonical schema groups agreed at Stage 1
NUMERIC_CONTINUOUS_COLS: List[str] = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CODED_NOMINAL_INT_COLS: List[str] = [
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

CATEGORICAL_COLS: List[str] = [
    "Month",
    "VisitorType",
    "Weekend",
] + CODED_NOMINAL_INT_COLS

TARGET_COL: str = "Revenue"

CHRONOLOGICAL_MONTHS: List[str] = [
    "Feb",
    "Mar",
    "May",
    "June",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]

PALETTE_REVENUE: Dict[bool, str] = {False: "#4C72B0", True: "#DD8452"}
PALETTE_VISITOR: Dict[str, str] = {
    "Returning_Visitor": "#4C72B0",
    "New_Visitor": "#55A868",
    "Other": "#C44E52",
}


def configure_plot_style() -> None:
    """Apply clean, readable publication styling for all EDA charts."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 200,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.titlesize": 14,
            "figure.titleweight": "bold",
        }
    )


def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Load the raw UCI Online Shoppers dataset without modifying values."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def build_schema_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Return column-level schema, semantic type, missingness, and cardinality table."""
    semantic_map = {
        "Administrative": "Numerical (Discrete Count)",
        "Administrative_Duration": "Numerical (Continuous, sec)",
        "Informational": "Numerical (Discrete Count)",
        "Informational_Duration": "Numerical (Continuous, sec)",
        "ProductRelated": "Numerical (Discrete Count)",
        "ProductRelated_Duration": "Numerical (Continuous, sec)",
        "BounceRates": "Numerical (Continuous Rate [0, 0.2])",
        "ExitRates": "Numerical (Continuous Rate [0, 0.2])",
        "PageValues": "Numerical (Continuous Value)",
        "SpecialDay": "Numerical / Ordinal Closeness [0, 1]",
        "Month": "Categorical (Temporal, 10 months)",
        "OperatingSystems": "Categorical (Nominal ID stored as int)",
        "Browser": "Categorical (Nominal ID stored as int)",
        "Region": "Categorical (Nominal ID stored as int)",
        "TrafficType": "Categorical (Nominal ID stored as int)",
        "VisitorType": "Categorical (Nominal String)",
        "Weekend": "Boolean Flag",
        "Revenue": "Boolean Target Label",
    }
    rows = []
    for col in df.columns:
        series = df[col]
        n_missing = int(series.isna().sum())
        n_unique = int(series.nunique(dropna=False))
        sample_vals = ", ".join(map(str, series.unique()[:4]))
        rows.append(
            {
                "column": col,
                "pandas_dtype": str(series.dtype),
                "semantic_type": semantic_map.get(col, "Unknown"),
                "missing_count": n_missing,
                "missing_pct": round(n_missing / len(df) * 100, 3),
                "n_unique": n_unique,
                "sample_values": sample_vals,
            }
        )
    return pd.DataFrame(rows)


def build_numeric_distribution_audit(df: pd.DataFrame) -> pd.DataFrame:
    """Compute distribution, zero-inflation, and IQR outlier summary for numerical columns."""
    rows = []
    for col in NUMERIC_CONTINUOUS_COLS:
        s = df[col]
        q1, median, q3 = s.quantile([0.25, 0.50, 0.75])
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        lower_fence = q1 - 1.5 * iqr
        iqr_outliers = int(((s > upper_fence) | (s < lower_fence)).sum())
        n_zeros = int((s == 0).sum())
        n_neg = int((s < 0).sum())
        rows.append(
            {
                "feature": col,
                "min": round(float(s.min()), 4),
                "q25": round(float(q1), 4),
                "median": round(float(median), 4),
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "q75": round(float(q3), 4),
                "p99": round(float(s.quantile(0.99)), 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(s.skew()), 3),
                "kurtosis": round(float(s.kurtosis()), 3),
                "zero_count": n_zeros,
                "zero_pct": round(n_zeros / len(df) * 100, 2),
                "negative_count": n_neg,
                "iqr_upper_fence": round(float(upper_fence), 4),
                "iqr_outlier_count": iqr_outliers,
                "iqr_outlier_pct": round(iqr_outliers / len(df) * 100, 2),
            }
        )
    return pd.DataFrame(rows)


def run_data_quality_checks(df: pd.DataFrame) -> Dict[str, object]:
    """Run duplicate, sentinel, logical consistency, and class balance checks."""
    feat_cols = [c for c in df.columns if c != TARGET_COL]
    exact_dups = df[df.duplicated(keep="first")]
    all_dup_rows = df[df.duplicated(keep=False)]
    feat_dup_groups = df[df.duplicated(subset=feat_cols, keep=False)].groupby(
        feat_cols, dropna=False
    )[TARGET_COL].nunique()

    # Check whitespace/sentinel strings on text columns
    sentinel_tokens = {"", "?", "na", "n/a", "null", "none", "nan", "unknown"}
    text_sentinels: Dict[str, int] = {}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        cleaned = df[col].astype(str).str.strip().str.lower()
        text_sentinels[col] = int(cleaned.isin(sentinel_tokens).sum())

    # Page count vs duration consistency
    consistency = {}
    for page_col, dur_col in [
        ("Administrative", "Administrative_Duration"),
        ("Informational", "Informational_Duration"),
        ("ProductRelated", "ProductRelated_Duration"),
    ]:
        consistency[f"{page_col}_eq_0_and_{dur_col}_gt_0"] = int(
            ((df[page_col] == 0) & (df[dur_col] > 0)).sum()
        )
        consistency[f"{page_col}_gt_0_and_{dur_col}_eq_0"] = int(
            ((df[page_col] > 0) & (df[dur_col] == 0)).sum()
        )

    all_zero_pages = int(
        (
            (df["Administrative"] == 0)
            & (df["Informational"] == 0)
            & (df["ProductRelated"] == 0)
        ).sum()
    )

    present_months = set(df["Month"].unique())
    expected_months = {
        "Jan", "Feb", "Mar", "Apr", "May", "June",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    }
    missing_months = sorted(expected_months - present_months)

    rev_counts = df[TARGET_COL].value_counts()
    return {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "total_missing_cells": int(df.isna().sum().sum()),
        "total_inf_cells": int(
            np.isinf(df.select_dtypes(include=[np.number]).to_numpy()).sum()
        ),
        "text_sentinels": text_sentinels,
        "exact_duplicate_rows_extra": int(len(exact_dups)),
        "exact_duplicate_rows_total_involved": int(len(all_dup_rows)),
        "duplicate_revenue_distribution": exact_dups[TARGET_COL].value_counts().to_dict(),
        "duplicate_single_product_zero_dur": int(
            ((exact_dups["ProductRelated"] == 1) & (exact_dups["ProductRelated_Duration"] == 0)).sum()
        ),
        "conflicting_feature_duplicate_groups": int((feat_dup_groups > 1).sum()),
        "all_zero_page_sessions": all_zero_pages,
        "consistency_checks": consistency,
        "bounce_gt_exit_count": int((df["BounceRates"] > df["ExitRates"]).sum()),
        "bounce_eq_0_20_count": int((df["BounceRates"] == 0.20).sum()),
        "exit_eq_0_20_count": int((df["ExitRates"] == 0.20).sum()),
        "missing_months": missing_months,
        "visitor_type_other_count": int((df["VisitorType"] == "Other").sum()),
        "revenue_false_count": int(rev_counts.get(False, 0)),
        "revenue_true_count": int(rev_counts.get(True, 0)),
        "conversion_rate_pct": round(float(df[TARGET_COL].mean() * 100), 2),
        "imbalance_ratio_neg_to_pos": round(
            float(rev_counts.get(False, 0) / max(rev_counts.get(True, 1), 1)), 2
        ),
    }


def compute_revenue_comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compare numerical session metrics by Revenue with Mann-Whitney U tests."""
    cols = [
        "PageValues",
        "ExitRates",
        "BounceRates",
        "ProductRelated",
        "ProductRelated_Duration",
        "Administrative",
        "Administrative_Duration",
        "Informational",
        "Informational_Duration",
        "SpecialDay",
    ]
    rows = []
    neg = df[df[TARGET_COL] == False]  # noqa: E712
    pos = df[df[TARGET_COL] == True]  # noqa: E712
    for col in cols:
        u_stat, p_val = stats.mannwhitneyu(neg[col], pos[col], alternative="two-sided")
        spearman_r, _ = stats.spearmanr(df[col], df[TARGET_COL].astype(int))
        rows.append(
            {
                "feature": col,
                "no_rev_mean": round(float(neg[col].mean()), 4),
                "no_rev_median": round(float(neg[col].median()), 4),
                "rev_mean": round(float(pos[col].mean()), 4),
                "rev_median": round(float(pos[col].median()), 4),
                "spearman_r_with_revenue": round(float(spearman_r), 4),
                "mann_whitney_u": round(float(u_stat), 1),
                "p_value": float(p_val),
            }
        )
    return pd.DataFrame(rows)


def compute_categorical_summary(
    df: pd.DataFrame, col: str, order: List[str] | None = None
) -> pd.DataFrame:
    """Summarize session count, traffic share, conversions, and conversion rate for a category."""
    summary = (
        df.groupby(col, dropna=False)[TARGET_COL]
        .agg(
            sessions="count",
            conversions="sum",
            conversion_rate_pct=lambda s: s.mean() * 100.0,
        )
        .reset_index()
    )
    summary["traffic_share_pct"] = summary["sessions"] / len(df) * 100.0
    if order is not None:
        summary[col] = pd.Categorical(summary[col], categories=order, ordered=True)
        summary = summary.sort_values(col).reset_index(drop=True)
    else:
        summary = summary.sort_values("sessions", ascending=False).reset_index(drop=True)
    return summary


# ---------------------------------------------------------------------------
# Visualization generators (Member 1: 6 publication-ready EDA figures)
# ---------------------------------------------------------------------------

def _finalize_figure(fig: plt.Figure, out_path: Path | None, show: bool) -> None:
    """Save figure if an output path is provided, optionally display inline, and close."""
    fig.tight_layout()
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_fig1_target_and_audit(
    df: pd.DataFrame,
    num_audit: pd.DataFrame,
    out_path: Path | None = None,
    show: bool = False,
) -> None:
    """Figure 1: Target imbalance and zero-inflation vs naive IQR outlier trap."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), gridspec_kw={"width_ratios": [1, 1.6]})

    # Panel A: Target distribution
    ax = axes[0]
    counts = df[TARGET_COL].value_counts().reindex([False, True])
    labels = ["No Purchase (False)", "Purchase (True)"]
    colors = [PALETTE_REVENUE[False], PALETTE_REVENUE[True]]
    bars = ax.bar(labels, counts.values, color=colors, width=0.55, edgecolor="#222222", linewidth=0.8)
    for bar, cnt in zip(bars, counts.values):
        pct = cnt / len(df) * 100
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 220,
            f"{cnt:,}\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, counts.max() * 1.18)
    ax.set_ylabel("Number of Sessions")
    ax.set_title("A. Target Class Distribution (5.46 : 1 Imbalance)")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

    # Panel B: Zero-inflation vs IQR-flagged percentages
    ax2 = axes[1]
    sorted_audit = num_audit.sort_values("zero_pct", ascending=True)
    y = np.arange(len(sorted_audit))
    h = 0.38
    ax2.barh(
        y - h / 2,
        sorted_audit["zero_pct"],
        height=h,
        label="Exact Zeros (%)",
        color="#4C72B0",
        alpha=0.9,
    )
    ax2.barh(
        y + h / 2,
        sorted_audit["iqr_outlier_pct"],
        height=h,
        label="IQR-Flagged (> Q3 + 1.5·IQR) (%)",
        color="#C44E52",
        alpha=0.85,
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(sorted_audit["feature"])
    ax2.set_xlabel("Percentage of Sessions (%)")
    ax2.set_xlim(0, 102)
    ax2.set_title("B. Zero-Inflation & Naive IQR Trap (0 NaNs; 125 Exact Duplicates)")
    ax2.legend(loc="lower right", frameon=True)
    for yi, (zp, op) in enumerate(zip(sorted_audit["zero_pct"], sorted_audit["iqr_outlier_pct"])):
        ax2.text(zp + 1.0, yi - h / 2, f"{zp:.1f}%", va="center", fontsize=8)
        ax2.text(op + 1.0, yi + h / 2, f"{op:.1f}%", va="center", fontsize=8)

    fig.suptitle(
        "Dataset Audit Overview: Class Imbalance, Zero-Inflation & Outlier Trap (n = 12,330)",
        y=1.01,
    )
    _finalize_figure(fig, out_path, show)


def plot_fig2_numerical_distributions(
    df: pd.DataFrame, out_path: Path | None = None, show: bool = False
) -> None:
    """Figure 2: Log1p/rate distributions of 6 key numerical metrics stratified by Revenue."""
    configure_plot_style()
    specs = [
        ("PageValues", True, "log1p(PageValues)"),
        ("ProductRelated", True, "log1p(ProductRelated Pages)"),
        ("ProductRelated_Duration", True, "log1p(ProductRelated Duration, sec)"),
        ("Administrative", True, "log1p(Administrative Pages)"),
        ("BounceRates", False, "BounceRates (0 to 0.20)"),
        ("ExitRates", False, "ExitRates (0 to 0.20)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
    axes = axes.ravel()

    for ax, (col, use_log1p, xlabel) in zip(axes, specs):
        for rev_val, label in [(False, "No Purchase"), (True, "Purchase")]:
            vals = df.loc[df[TARGET_COL] == rev_val, col]
            plot_vals = np.log1p(vals) if use_log1p else vals
            sns.kdeplot(
                plot_vals,
                ax=ax,
                color=PALETTE_REVENUE[rev_val],
                fill=True,
                alpha=0.35,
                linewidth=1.8,
                label=f"{label} (med={vals.median():.2f})",
                warn_singular=False,
            )
            med_plot = np.log1p(vals.median()) if use_log1p else vals.median()
            ax.axvline(med_plot, color=PALETTE_REVENUE[rev_val], linestyle="--", linewidth=1.2)
        ax.set_title(f"{col} (skew = {df[col].skew():.2f})")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Density")
        ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle(
        "Distributions of Key Session Metrics by Purchase Outcome (Dashed = Group Median)",
        y=1.01,
    )
    _finalize_figure(fig, out_path, show)


def _plot_volume_and_rate(
    ax: plt.Axes,
    summary: pd.DataFrame,
    cat_col: str,
    title: str,
    rotate_xticks: int = 0,
) -> None:
    """Shared dual-axis bar+rate helper with non-overlapping x-tick sample counts."""
    x = np.arange(len(summary))
    ax.bar(
        x,
        summary["sessions"],
        color="#4C72B0",
        alpha=0.78,
        width=0.58,
        label="Sessions",
    )
    tick_labels = [
        f"{label}\n({cnt:,})"
        for label, cnt in zip(summary[cat_col].astype(str), summary["sessions"])
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels, rotation=rotate_xticks, fontsize=8.5)
    ax.set_ylabel("Session Count", color="#2B4C7E")
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(0, summary["sessions"].max() * 1.18)
    ax.set_title(title)

    ax2 = ax.twinx()
    ax2.plot(
        x,
        summary["conversion_rate_pct"],
        color="#DD8452",
        marker="o",
        linewidth=2.3,
        markersize=6.5,
        label="Conversion Rate (%)",
    )
    ax2.set_ylabel("Conversion Rate (%)", color="#B35929")
    ax2.set_ylim(0, max(33.0, summary["conversion_rate_pct"].max() * 1.24))
    ax2.grid(False)

    for xi, rate in enumerate(summary["conversion_rate_pct"]):
        ax2.annotate(
            f"{rate:.1f}%",
            (xi, rate),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#8F360D",
            bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "#DD8452", "alpha": 0.9},
        )


def plot_fig3_categorical_profiles(
    df: pd.DataFrame, out_path: Path | None = None, show: bool = False
) -> None:
    """Figure 3: Categorical & coded-integer attribute volume and conversion patterns."""
    configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5))

    # A: VisitorType
    vt_sum = compute_categorical_summary(df, "VisitorType")
    _plot_volume_and_rate(axes[0, 0], vt_sum, "VisitorType", "A. VisitorType: Traffic Share vs. Conversion Rate")

    # B: Month (chronological, Jan & Apr absent)
    m_sum = compute_categorical_summary(df, "Month", order=CHRONOLOGICAL_MONTHS)
    _plot_volume_and_rate(
        axes[0, 1],
        m_sum,
        "Month",
        "B. Month (Jan & Apr Absent from Dataset)",
    )

    # C: Weekend & SpecialDay
    sd_sum = compute_categorical_summary(
        df, "SpecialDay", order=sorted(df["SpecialDay"].unique())
    )
    _plot_volume_and_rate(
        axes[1, 0],
        sd_sum,
        "SpecialDay",
        "C. SpecialDay Closeness (0 = Non-Holiday; >0 Only in Feb/May)",
    )

    # D: Top 10 TrafficType IDs (demonstrating nominal integer coding & long tail)
    tt_top = compute_categorical_summary(df, "TrafficType").head(10)
    tt_top["TrafficType"] = "ID " + tt_top["TrafficType"].astype(str)
    _plot_volume_and_rate(
        axes[1, 1],
        tt_top,
        "TrafficType",
        "D. Top 10 TrafficType IDs (20 Nominal Codes; IDs 12 & 17 Have 1 Row)",
        rotate_xticks=25,
    )

    fig.suptitle(
        "Categorical & Coded-Integer Feature Profiles: Session Volume vs. Conversion Rate",
        y=1.01,
    )
    _finalize_figure(fig, out_path, show)


def plot_fig4_correlations_and_collinearity(
    df: pd.DataFrame, out_path: Path | None = None, show: bool = False
) -> None:
    """Figure 4: Spearman correlation matrix and BounceRates-ExitRates collinearity."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1]})

    corr_cols = [
        "Administrative",
        "Administrative_Duration",
        "Informational",
        "Informational_Duration",
        "ProductRelated",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "PageValues",
        "SpecialDay",
        "Weekend",
        "Revenue",
    ]
    df_corr = df[corr_cols].copy()
    df_corr["Weekend"] = df_corr["Weekend"].astype(int)
    df_corr["Revenue"] = df_corr["Revenue"].astype(int)
    corr_mat = df_corr.corr(method="spearman")
    mask = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)

    sns.heatmap(
        corr_mat,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-0.8,
        vmax=1.0,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 8},
        ax=axes[0],
    )
    axes[0].set_title("A. Spearman Rank Correlation Matrix (Skew-Robust)")
    axes[0].tick_params(axis="x", rotation=40)

    # Panel B: BounceRates vs ExitRates collinearity & 0.20 boundary
    ax_sc = axes[1]
    for rev_val, label, alpha, size in [
        (False, "No Purchase (n=10,422)", 0.35, 18),
        (True, "Purchase (n=1,908)", 0.60, 22),
    ]:
        sub = df[df[TARGET_COL] == rev_val]
        ax_sc.scatter(
            sub["BounceRates"],
            sub["ExitRates"],
            color=PALETTE_REVENUE[rev_val],
            alpha=alpha,
            s=size,
            label=label,
            edgecolors="none",
        )
    ax_sc.plot([0, 0.205], [0, 0.205], linestyle="--", color="#333333", linewidth=1.2, label="Bounce = Exit")
    ax_sc.annotate(
        "700 sessions at Bounce = 0.20\n(only 3 purchases: 0.43%)",
        xy=(0.20, 0.20),
        xytext=(0.095, 0.175),
        arrowprops={"arrowstyle": "->", "color": "#222222"},
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF8E7", "ec": "#D99B26"},
    )
    pearson_r = df["BounceRates"].corr(df["ExitRates"], method="pearson")
    ax_sc.set_title(f"B. BounceRates vs. ExitRates (Pearson r = {pearson_r:.3f})")
    ax_sc.set_xlabel("BounceRates")
    ax_sc.set_ylabel("ExitRates")
    ax_sc.set_xlim(-0.005, 0.212)
    ax_sc.set_ylim(-0.005, 0.212)
    ax_sc.legend(loc="lower right", frameon=True, fontsize=8.5)

    fig.suptitle(
        "Feature Relationships: Rank Correlations & Severe Multicollinearity",
        y=1.01,
    )
    _finalize_figure(fig, out_path, show)


def plot_fig5_pagevalues_and_product_depth(
    df: pd.DataFrame, out_path: Path | None = None, show: bool = False
) -> None:
    """Figure 5: PageValues regimes, ProductRelated depth, and Duration anomalies."""
    configure_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2))

    # Panel A: PageValues bucket conversion rate
    pv_bins = pd.cut(
        df["PageValues"],
        bins=[-0.001, 0.0, 10.0, 25.0, 50.0, df["PageValues"].max() + 1.0],
        labels=["0 (Zero)", "(0, 10]", "(10, 25]", "(25, 50]", "> 50"],
    )
    pv_df = (
        df.assign(pv_bucket=pv_bins)
        .groupby("pv_bucket", observed=False)[TARGET_COL]
        .agg(sessions="count", conv_rate=lambda s: s.mean() * 100)
        .reset_index()
    )
    bars = axes[0].bar(
        pv_df["pv_bucket"].astype(str),
        pv_df["conv_rate"],
        color=["#4C72B0", "#7AA6D6", "#E59866", "#DD8452", "#B84A24"],
        edgecolor="#222222",
        linewidth=0.7,
    )
    for bar, (_, row) in zip(bars, pv_df.iterrows()):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            row["conv_rate"] + 1.8,
            f"{row['conv_rate']:.1f}%\n(n={row['sessions']:,})",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
        )
    axes[0].set_ylim(0, 96)
    axes[0].set_xlabel("PageValues Regime")
    axes[0].set_ylabel("Conversion Rate (%)")
    axes[0].set_title("A. Conversion Rate by PageValues Regime")

    # Panel B: ProductRelated & ProductRelated_Duration boxplots (log1p)
    melted = pd.DataFrame(
        {
            "Revenue": np.where(df[TARGET_COL], "Purchase", "No Purchase"),
            "log1p(ProductRelated)": np.log1p(df["ProductRelated"]),
            "log1p(ProductRelated_Duration)": np.log1p(df["ProductRelated_Duration"]),
        }
    ).melt(id_vars="Revenue", var_name="Metric", value_name="log1p Value")
    sns.boxplot(
        data=melted,
        x="Metric",
        y="log1p Value",
        hue="Revenue",
        palette={"No Purchase": PALETTE_REVENUE[False], "Purchase": PALETTE_REVENUE[True]},
        ax=axes[1],
        width=0.55,
        fliersize=2,
    )
    axes[1].set_title("B. Product Browsing Depth by Purchase Outcome")
    axes[1].set_xlabel("")
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["log1p(Pages)", "log1p(Duration, s)"])
    axes[1].legend(loc="lower right", frameon=True)

    # Panel C: ProductRelated vs ProductRelated_Duration scatter
    ax_c = axes[2]
    for rev_val, label, alpha in [(False, "No Purchase", 0.30), (True, "Purchase", 0.55)]:
        sub = df[df[TARGET_COL] == rev_val]
        ax_c.scatter(
            sub["ProductRelated"],
            np.log1p(sub["ProductRelated_Duration"]),
            color=PALETTE_REVENUE[rev_val],
            alpha=alpha,
            s=14,
            label=label,
            edgecolors="none",
        )
    ax_c.axhline(0, color="#C44E52", linestyle=":", linewidth=1.2)
    ax_c.annotate(
        "717 sessions with ProductRelated > 0\nbut Duration = 0s (7 purchases)",
        xy=(40, 0.05),
        xytext=(190, 1.5),
        arrowprops={"arrowstyle": "->", "color": "#C44E52"},
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.3", "fc": "#FFF0F0", "ec": "#C44E52"},
    )
    ax_c.set_title("C. Product Pages vs. Log Duration")
    ax_c.set_xlabel("ProductRelated (Pages)")
    ax_c.set_ylabel("log1p(ProductRelated_Duration)")
    ax_c.legend(loc="lower right", frameon=True)

    fig.suptitle(
        "Core Purchasing Signals: PageValues Separation & Product Engagement Depth",
        y=1.02,
    )
    _finalize_figure(fig, out_path, show)


def plot_fig6_visitortype_characteristics(
    df: pd.DataFrame, out_path: Path | None = None, show: bool = False
) -> None:
    """Figure 6: VisitorType breakdown across PageValues, BounceRates, ExitRates & ProductRelated."""
    configure_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    order = ["New_Visitor", "Returning_Visitor", "Other"]
    df_plot = df.copy()
    df_plot["Outcome"] = np.where(df_plot[TARGET_COL], "Purchase", "No Purchase")

    # Panel A: Mean PageValues & Conversion Rate by VisitorType
    vt_pv = (
        df_plot.groupby("VisitorType")
        .agg(
            mean_pv=("PageValues", "mean"),
            pct_zero_bounce=("BounceRates", lambda s: (s == 0).mean() * 100),
            conv_rate=("Revenue", lambda s: s.mean() * 100),
        )
        .reindex(order)
        .reset_index()
    )
    x = np.arange(len(order))
    w = 0.27
    b1 = axes[0, 0].bar(x - w, vt_pv["conv_rate"], width=w, color="#DD8452", label="Conversion Rate (%)")
    b2 = axes[0, 0].bar(x, vt_pv["pct_zero_bounce"], width=w, color="#55A868", label="Zero-Bounce Sessions (%)")
    b3 = axes[0, 0].bar(x + w, vt_pv["mean_pv"], width=w, color="#4C72B0", label="Mean PageValues")
    for bars, fmt in ((b1, "{:.1f}%"), (b2, "{:.1f}%"), (b3, "{:.1f}")):
        for bar in bars:
            h = bar.get_height()
            axes[0, 0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.4,
                fmt.format(h),
                ha="center",
                fontsize=8,
                fontweight="bold",
            )
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(order)
    axes[0, 0].set_ylim(0, 102)
    axes[0, 0].set_ylabel("Percentage (%) / Mean PageValues")
    axes[0, 0].set_title("A. Conversion Rate, Zero-Bounce Share & Mean PageValues")
    axes[0, 0].legend(loc="upper right", frameon=True, fontsize=8.5)

    mean_marker = {
        "marker": "D",
        "markerfacecolor": "white",
        "markeredgecolor": "#222222",
        "markersize": 5.5,
    }

    # Panel B: BounceRates by VisitorType & Outcome
    sns.boxplot(
        data=df_plot,
        x="VisitorType",
        y="BounceRates",
        hue="Outcome",
        order=order,
        palette={"No Purchase": PALETTE_REVENUE[False], "Purchase": PALETTE_REVENUE[True]},
        ax=axes[0, 1],
        showfliers=False,
        showmeans=True,
        meanprops=mean_marker,
    )
    axes[0, 1].set_title("B. BounceRates by VisitorType (Diamond = Mean, Fliers Hidden)")
    axes[0, 1].set_xlabel("")
    axes[0, 1].legend(loc="upper left", frameon=True)

    # Panel C: ExitRates by VisitorType & Outcome
    sns.boxplot(
        data=df_plot,
        x="VisitorType",
        y="ExitRates",
        hue="Outcome",
        order=order,
        palette={"No Purchase": PALETTE_REVENUE[False], "Purchase": PALETTE_REVENUE[True]},
        ax=axes[1, 0],
        showfliers=False,
        showmeans=True,
        meanprops=mean_marker,
    )
    axes[1, 0].set_title("C. ExitRates by VisitorType (Diamond = Mean, Fliers Hidden)")
    axes[1, 0].set_xlabel("VisitorType")
    axes[1, 0].legend(loc="upper left", frameon=True)

    # Panel D: ProductRelated pages by VisitorType & Outcome
    sns.boxplot(
        data=df_plot,
        x="VisitorType",
        y="ProductRelated",
        hue="Outcome",
        order=order,
        palette={"No Purchase": PALETTE_REVENUE[False], "Purchase": PALETTE_REVENUE[True]},
        ax=axes[1, 1],
        showfliers=False,
        showmeans=True,
        meanprops=mean_marker,
    )
    axes[1, 1].set_title("D. ProductRelated Pages by VisitorType (Diamond = Mean, Fliers Hidden)")
    axes[1, 1].set_xlabel("VisitorType")
    axes[1, 1].legend(loc="upper right", frameon=True)

    fig.suptitle(
        "Session Characteristics by VisitorType: Explaining the New-Visitor Conversion Advantage",
        y=1.01,
    )
    _finalize_figure(fig, out_path, show)
