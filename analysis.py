"""Marketing Analytics - Business Questions (Sections 1-9)

Run:
    python analysis.py

Required packages:
    pandas, numpy

The script reads the cleaned customer-level marketing dataset, calculates answers
for all 72 dashboard questions, prints key results, and saves each question's
result as a CSV file under analysis_outputs/.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

PRODUCT_COLS = [
    "mntwines",
    "mntfruits",
    "mntmeatproducts",
    "mntfishproducts",
    "mntsweetproducts",
    "mntgoldprods",
]

PRODUCT_LABELS = {
    "mntwines": "Wines",
    "mntfruits": "Fruits",
    "mntmeatproducts": "Meat",
    "mntfishproducts": "Fish",
    "mntsweetproducts": "Sweets",
    "mntgoldprods": "Gold Products",
}

CHANNEL_COLS = ["numwebpurchases", "numcatalogpurchases", "numstorepurchases"]
CHANNEL_LABELS = {
    "numwebpurchases": "Web",
    "numcatalogpurchases": "Catalog",
    "numstorepurchases": "Store",
}

CAMPAIGN_COLS = [
    "acceptedcmp1",
    "acceptedcmp2",
    "acceptedcmp3",
    "acceptedcmp4",
    "acceptedcmp5",
]

# -----------------------------------------------------------------------------
# HELPER FUNCTIONS
# -----------------------------------------------------------------------------


def find_input_file(user_path: str | None) -> Path:
    """Locate the cleaned CSV relative to this script or the current working directory."""
    project_dir = Path(__file__).resolve().parent
    candidates: list[Path] = []

    if user_path:
        supplied = Path(user_path).expanduser()
        candidates.append(supplied)
        if not supplied.is_absolute():
            candidates.append(project_dir / supplied)

    relative_candidates = [
        Path("Cleaned Data") / "marketing_cleaned.csv",
        Path("Cleaned Data") / "cleaned_data.csv",
        Path("Cleaned_Data") / "marketing_cleaned.csv",
        Path("marketing_cleaned.csv"),
    ]
    candidates.extend(project_dir / p for p in relative_candidates)
    candidates.extend(Path.cwd() / p for p in relative_candidates)

    # Also allow a similarly named CSV inside the Cleaned Data folder.
    for folder in (project_dir / "Cleaned Data", Path.cwd() / "Cleaned Data"):
        if folder.is_dir():
            candidates.extend(sorted(folder.glob("*.csv")))

    # Remove duplicate paths while retaining search order.
    unique_candidates = []
    seen = set()
    for candidate in candidates:
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)

    for candidate in unique_candidates:
        if candidate.exists() and candidate.is_file():
            return candidate.resolve()

    tried = "\n".join(f"  - {p}" for p in unique_candidates)
    raise FileNotFoundError(
        "Could not locate the cleaned marketing CSV. Expected it at "
        "'Cleaned Data/marketing_cleaned.csv' beside analysis.py. Tried:\n" + tried
    )


def save_result(
    output_root: Path,
    section_folder: str,
    question_number: int,
    question_text: str,
    result: Union[pd.DataFrame, pd.Series, dict, list, tuple, int, float, str, np.number],
) -> pd.DataFrame:
    """Save a question result as CSV and print a readable preview."""
    section_dir = output_root / section_folder
    section_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(result, pd.DataFrame):
        out = result.copy()
    elif isinstance(result, pd.Series):
        out = result.rename("value").reset_index()
    elif isinstance(result, dict):
        out = pd.DataFrame([result])
    elif isinstance(result, (list, tuple)):
        out = pd.DataFrame(result)
    else:
        out = pd.DataFrame({"answer": [result]})

    file_name = f"Q{question_number:02d}.csv"
    out.to_csv(section_dir / file_name, index=False, encoding="utf-8-sig")

    print(f"\nQ{question_number}. {question_text}")
    if out.empty:
        print("  No rows available for this result.")
    else:
        with pd.option_context(
            "display.max_rows", 18,
            "display.max_columns", 15,
            "display.width", 180,
            "display.max_colwidth", 45,
        ):
            print(out.head(18).to_string(index=False))
            if len(out) > 18:
                print(f"... {len(out) - 18} more rows saved in {file_name}")
    return out


def safe_corr(data: pd.DataFrame, x: str, y: str, method: str = "pearson") -> float:
    """Calculate Pearson or Spearman correlation without requiring SciPy.

    Pandas delegates Series.corr(method="spearman") to SciPy, which is not
    installed in every environment. Spearman is Pearson correlation on ranks,
    so ranking the columns first keeps this script dependency-light.
    """
    pair = data[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(pair) < 2 or pair[x].nunique() < 2 or pair[y].nunique() < 2:
        return float("nan")

    if method.lower() == "spearman":
        x_values = pair[x].rank(method="average")
        y_values = pair[y].rank(method="average")
        return float(x_values.corr(y_values, method="pearson"))
    if method.lower() == "pearson":
        return float(pair[x].corr(pair[y], method="pearson"))
    raise ValueError(f"Unsupported correlation method: {method}")


def quantile_group(series: pd.Series, labels: list[str], prefix: str = "Q") -> pd.Series:
    """Create robust quantile bands even when duplicate cut points exist."""
    valid = series.notna()
    result = pd.Series(index=series.index, dtype="object")
    if valid.sum() == 0:
        return result
    q = min(len(labels), int(series[valid].nunique()))
    if q <= 1:
        result.loc[valid] = labels[0]
        return result
    chosen_labels = labels[:q]
    # Rank first breaks ties consistently so qcut can form the requested groups.
    ranked = series.loc[valid].rank(method="first")
    result.loc[valid] = pd.qcut(ranked, q=q, labels=chosen_labels).astype(str)
    return result


def group_agg(
    data: pd.DataFrame,
    group_col: str,
    metrics: dict[str, tuple[str, str]],
    sort_by: str | None = None,
    ascending: bool = False,
) -> pd.DataFrame:
    """Flexible groupby aggregation: output_name -> (source_column, agg)."""
    agg_spec = {out: pd.NamedAgg(column=src, aggfunc=func) for out, (src, func) in metrics.items()}
    result = data.groupby(group_col, dropna=False).agg(**agg_spec).reset_index()
    if sort_by and sort_by in result.columns:
        result = result.sort_values(sort_by, ascending=ascending)
    return result


def add_percent_column(
    table: pd.DataFrame,
    count_col: str,
    percent_col: str = "share_pct",
) -> pd.DataFrame:
    table = table.copy()
    total = table[count_col].sum()
    table[percent_col] = (table[count_col] / total * 100) if total else 0.0
    return table


def print_section(title: str) -> None:
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


# -----------------------------------------------------------------------------
# LOAD AND PREPARE THE DATA
# -----------------------------------------------------------------------------


def load_and_prepare(input_file: Path) -> pd.DataFrame:
    df = pd.read_csv(input_file)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_", regex=False)

    required = [
        "id", "income_clean", "dt_customer", "recency", "education",
        "marital_status", "country", "year_birth", "kidhome", "teenhome",
        "response", "complain", *PRODUCT_COLS, *CHANNEL_COLS, *CAMPAIGN_COLS,
    ]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"The cleaned dataset is missing required columns: {missing_cols}")

    # Convert date and key numeric fields to suitable data types.
    df["dt_customer"] = pd.to_datetime(df["dt_customer"], errors="coerce")
    numeric_cols = [
        "income_clean", "recency", "year_birth", "kidhome", "teenhome",
        "response", "complain", *PRODUCT_COLS, *CHANNEL_COLS,
        "numdealspurchases", "numwebvisitsmonth", *CAMPAIGN_COLS,
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Recalculate core measures from source columns so the results do not depend
    # on a possibly stale pre-calculated value in the CSV.
    df["total_spending_calc"] = df[PRODUCT_COLS].sum(axis=1, min_count=1)
    df["total_purchases_calc"] = df[CHANNEL_COLS].sum(axis=1, min_count=1)
    df["total_children_calc"] = df[["kidhome", "teenhome"]].sum(axis=1, min_count=1)
    df["total_campaigns_accepted_calc"] = df[CAMPAIGN_COLS].sum(axis=1, min_count=1)
    df["accepted_any_campaign_calc"] = (df["total_campaigns_accepted_calc"] > 0).astype(int)

    # Use calculated values for reporting.
    df["total_spending"] = df["total_spending_calc"]
    df["total_purchases"] = df["total_purchases_calc"]
    df["total_children"] = df["total_children_calc"]
    df["total_campaigns_accepted"] = df["total_campaigns_accepted_calc"]
    df["accepted_any_campaign"] = df["accepted_any_campaign_calc"]

    # Age was previously engineered in the cleaned CSV. This is a provisional
    # age field because the dataset dictionary does not specify an exact snapshot date.
    if "age" not in df.columns:
        # Do not silently use today's year; use this only as a clearly provisional reference.
        df["age"] = 2014 - df["year_birth"]
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["age_review_flag"] = (~df["age"].between(18, 100)).astype(int)
    df["age_group"] = pd.cut(
        df["age"].where(df["age_review_flag"] == 0),
        bins=[17, 29, 39, 49, 59, 69, 100],
        labels=["18-29", "30-39", "40-49", "50-59", "60-69", "70-100"],
        include_lowest=True,
    ).astype("object")
    df["age_group"] = df["age_group"].fillna("Review Age")

    # Use existing segment columns where provided; create a fallback only if absent.
    if "spending_segment" not in df.columns:
        df["spending_segment"] = quantile_group(
            df["total_spending"], ["Low", "Medium", "High", "Premium"]
        )
    if "recency_segment" not in df.columns:
        df["recency_segment"] = pd.cut(
            df["recency"],
            bins=[-1, 30, 60, 90, 999999],
            labels=["Recently Active", "Moderately Active", "Less Active", "Inactive Candidate"],
        ).astype("object")
    if "marital_segment" not in df.columns:
        df["marital_segment"] = df["marital_status"].replace(
            {"YOLO": "Other", "Absurd": "Other", "Alone": "Other"}
        )

    df["income_band"] = quantile_group(
        df["income_clean"], ["Low Income", "Lower-Middle Income", "Upper-Middle Income", "High Income"]
    )

    return df


# -----------------------------------------------------------------------------
# SECTION 1 - EXECUTIVE OVERVIEW & MARKETING PERFORMANCE
# -----------------------------------------------------------------------------


def section_1(df: pd.DataFrame, out: Path) -> None:
    folder = "section_01_executive_overview"
    print_section("SECTION 1 - EXECUTIVE OVERVIEW & MARKETING PERFORMANCE")

    # Q1. What is the total number of customers in the dataset?
    save_result(out, folder, 1, "What is the total number of customers in the dataset?", {
        "total_customer_records": len(df),
        "unique_customers": df["id"].nunique(),
    })

    # Q2. What is the total spending generated across all product categories?
    save_result(out, folder, 2, "What is the total spending across all product categories?", {
        "total_customer_spending_2yr": df["total_spending"].sum(),
    })

    # Q3. What is the average spending per customer?
    save_result(out, folder, 3, "What is the average spending per customer?", {
        "average_spending_per_customer": df["total_spending"].mean(),
        "median_spending_per_customer": df["total_spending"].median(),
    })

    # Q4. Which product category contributes the highest percentage of total spending?
    product_total = df[PRODUCT_COLS].sum().rename_axis("product_column").reset_index(name="total_spending")
    product_total["product_category"] = product_total["product_column"].map(PRODUCT_LABELS)
    product_total["contribution_pct"] = product_total["total_spending"] / product_total["total_spending"].sum() * 100
    product_total = product_total.sort_values("total_spending", ascending=False)
    save_result(out, folder, 4, "Which product category contributes the highest percentage of total spending?", product_total)

    # Q5. Which sales channel has the highest purchase volume?
    channel_total = df[CHANNEL_COLS].sum().rename_axis("channel_column").reset_index(name="purchase_count")
    channel_total["sales_channel"] = channel_total["channel_column"].map(CHANNEL_LABELS)
    channel_total = channel_total.sort_values("purchase_count", ascending=False)
    save_result(out, folder, 5, "Which sales channel has the highest purchase volume?", channel_total)

    # Q6. What percentage of customers accepted at least one previous campaign?
    accepted_n = int(df["accepted_any_campaign"].sum())
    save_result(out, folder, 6, "What percentage of customers accepted at least one previous campaign?", {
        "customers_accepted_at_least_one_previous_campaign": accepted_n,
        "total_customers": df["id"].nunique(),
        "acceptance_rate_pct": accepted_n / df["id"].nunique() * 100 if df["id"].nunique() else np.nan,
    })

    # Q7. What is the overall response rate of the latest marketing campaign?
    save_result(out, folder, 7, "What is the overall response rate of the latest marketing campaign?", {
        "latest_campaign_responders": int(df["response"].sum()),
        "total_customers": df["id"].nunique(),
        "response_rate_pct": df["response"].mean() * 100,
    })

    # Q8. What proportion of customers falls into each spending segment?
    segment_counts = df["spending_segment"].value_counts(dropna=False).rename_axis("spending_segment").reset_index(name="customers")
    segment_counts["customer_share_pct"] = segment_counts["customers"] / len(df) * 100
    save_result(out, folder, 8, "What proportion of customers falls into each spending segment?", segment_counts)


# -----------------------------------------------------------------------------
# SECTION 2 - CUSTOMER DEMOGRAPHICS & HOUSEHOLD ANALYSIS
# -----------------------------------------------------------------------------


def section_2(df: pd.DataFrame, out: Path) -> None:
    folder = "section_02_customer_demographics"
    print_section("SECTION 2 - CUSTOMER DEMOGRAPHICS & HOUSEHOLD ANALYSIS")
    valid_age = df[df["age_group"] != "Review Age"].copy()

    # Q1. Which age group represents the largest customer base?
    age_counts = valid_age["age_group"].value_counts().rename_axis("age_group").reset_index(name="customers")
    age_counts["customer_share_pct"] = age_counts["customers"] / len(valid_age) * 100 if len(valid_age) else np.nan
    save_result(out, folder, 1, "Which age group represents the largest customer base? (Review Age rows excluded)", age_counts)

    # Q2. Which age group contributes the highest total customer spending?
    age_spend = valid_age.groupby("age_group", observed=False).agg(
        customers=("id", "nunique"), total_spending=("total_spending", "sum"),
        average_spending=("total_spending", "mean")
    ).reset_index().sort_values("total_spending", ascending=False)
    save_result(out, folder, 2, "Which age group contributes the highest total customer spending?", age_spend)

    # Q3. How does customer spending vary across different education levels?
    education_spend = df.groupby("education", dropna=False).agg(
        customers=("id", "nunique"), total_spending=("total_spending", "sum"),
        average_spending=("total_spending", "mean"), median_spending=("total_spending", "median")
    ).reset_index().sort_values("average_spending", ascending=False)
    save_result(out, folder, 3, "How does customer spending vary across different education levels?", education_spend)

    # Q4. Which marital status segment has the highest average spending?
    marital_spend = df.groupby("marital_segment", dropna=False).agg(
        customers=("id", "nunique"), total_spending=("total_spending", "sum"),
        average_spending=("total_spending", "mean")
    ).reset_index().sort_values("average_spending", ascending=False)
    save_result(out, folder, 4, "Which marital status segment has the highest average spending?", marital_spend)

    # Q5. Which country contributes the highest number of customers?
    country_count = df.groupby("country", dropna=False).agg(customers=("id", "nunique")).reset_index()
    country_count["customer_share_pct"] = country_count["customers"] / df["id"].nunique() * 100
    country_count = country_count.sort_values("customers", ascending=False)
    save_result(out, folder, 5, "Which country contributes the highest number of customers?", country_count)

    # Q6. Which country has the highest average spending per customer?
    country_spend = df.groupby("country", dropna=False).agg(
        customers=("id", "nunique"), total_spending=("total_spending", "sum"),
        average_spending_per_customer=("total_spending", "mean")
    ).reset_index().sort_values("average_spending_per_customer", ascending=False)
    save_result(out, folder, 6, "Which country has the highest average spending per customer?", country_spend)

    # Q7. How does household income influence customer spending behaviour?
    income_corr = pd.DataFrame([{
        "pearson_income_vs_spending": safe_corr(df, "income_clean", "total_spending", "pearson"),
        "spearman_income_vs_spending": safe_corr(df, "income_clean", "total_spending", "spearman"),
        "interpretation_note": "Correlation indicates association, not causation. income_clean includes imputed values.",
    }])
    income_band_spend = df.groupby("income_band", dropna=False).agg(
        customers=("id", "nunique"), average_income=("income_clean", "mean"),
        average_spending=("total_spending", "mean"), total_spending=("total_spending", "sum")
    ).reset_index()
    income_band_spend.insert(0, "result_type", "income_band_summary")
    income_corr.insert(0, "result_type", "correlation")
    income_result = pd.concat([income_corr, income_band_spend], ignore_index=True, sort=False)
    save_result(out, folder, 7, "How does household income relate to customer spending?", income_result)

    # Q8. How does the number of children in a household influence purchasing behaviour?
    household = df.groupby("total_children", dropna=False).agg(
        customers=("id", "nunique"), average_spending=("total_spending", "mean"),
        average_purchases=("total_purchases", "mean"), average_deal_purchases=("numdealspurchases", "mean")
    ).reset_index().sort_values("total_children")
    save_result(out, folder, 8, "How does the number of children in a household relate to purchasing behaviour?", household)


# -----------------------------------------------------------------------------
# SECTION 3 - PRODUCT PERFORMANCE & CUSTOMER SPENDING
# -----------------------------------------------------------------------------


def section_3(df: pd.DataFrame, out: Path) -> None:
    folder = "section_03_product_performance"
    print_section("SECTION 3 - PRODUCT PERFORMANCE & CUSTOMER SPENDING")

    product_long = df[PRODUCT_COLS + ["country", "age_group", "spending_segment", "response"]].melt(
        id_vars=["country", "age_group", "spending_segment", "response"],
        value_vars=PRODUCT_COLS, var_name="product_column", value_name="customer_product_spending"
    )
    product_long["product_category"] = product_long["product_column"].map(PRODUCT_LABELS)

    # Q1. Which product category contributes the highest total customer spending?
    product_totals = product_long.groupby("product_category").agg(
        total_spending=("customer_product_spending", "sum")
    ).reset_index().sort_values("total_spending", ascending=False)
    save_result(out, folder, 1, "Which product category contributes the highest total customer spending?", product_totals)

    # Q2. What is the percentage contribution of each product category to total spending?
    product_share = product_totals.copy()
    product_share["contribution_pct"] = product_share["total_spending"] / product_share["total_spending"].sum() * 100
    save_result(out, folder, 2, "What is the percentage contribution of each product category to total spending?", product_share)

    # Q3. Which product category has the highest average spending per customer?
    product_avg = product_long.groupby("product_category").agg(
        average_spending_per_customer=("customer_product_spending", "mean"),
        median_spending_per_customer=("customer_product_spending", "median"),
    ).reset_index().sort_values("average_spending_per_customer", ascending=False)
    save_result(out, folder, 3, "Which product category has the highest average spending per customer?", product_avg)

    # Q4. Which country spends the most on each product category?
    country_product = df.groupby("country")[PRODUCT_COLS].sum().reset_index().melt(
        id_vars="country", var_name="product_column", value_name="total_spending"
    )
    country_product["product_category"] = country_product["product_column"].map(PRODUCT_LABELS)
    country_product = country_product.sort_values(["product_category", "total_spending"], ascending=[True, False])
    country_product["rank_within_product"] = country_product.groupby("product_category")["total_spending"].rank(method="first", ascending=False).astype(int)
    save_result(out, folder, 4, "Which country spends the most on each product category?", country_product)

    # Q5. Which age group contributes the highest spending across product categories?
    age_product = df[df["age_group"] != "Review Age"].groupby("age_group", observed=False)[PRODUCT_COLS].sum().reset_index()
    age_product["all_product_spending"] = age_product[PRODUCT_COLS].sum(axis=1)
    age_product = age_product.sort_values("all_product_spending", ascending=False)
    age_product = age_product.rename(columns=PRODUCT_LABELS)
    save_result(out, folder, 5, "Which age group contributes the highest spending across product categories?", age_product)

    # Q6. Which spending segment contributes the most to individual product categories?
    segment_product = df.groupby("spending_segment", dropna=False)[PRODUCT_COLS].sum().reset_index()
    segment_product = segment_product.rename(columns=PRODUCT_LABELS)
    save_result(out, folder, 6, "How much does each customer spending segment contribute to each product category?", segment_product)

    # Q7. Are customers who spend more on wines also likely to spend more on meat?
    wine_meat = pd.DataFrame([{
        "pearson_wines_vs_meat": safe_corr(df, "mntwines", "mntmeatproducts", "pearson"),
        "spearman_wines_vs_meat": safe_corr(df, "mntwines", "mntmeatproducts", "spearman"),
        "note": "Correlation measures association; it does not prove one product purchase causes another.",
    }])
    save_result(out, folder, 7, "Are wine spend and meat spend associated?", wine_meat)

    # Q8. Which product categories are most popular among latest-campaign responders?
    responders = df[df["response"] == 1]
    response_products = pd.DataFrame({
        "product_column": PRODUCT_COLS,
        "product_category": [PRODUCT_LABELS[c] for c in PRODUCT_COLS],
        "total_spending_by_responders": [responders[c].sum() for c in PRODUCT_COLS],
        "average_spending_per_responder": [responders[c].mean() for c in PRODUCT_COLS],
        "responder_count": [responders["id"].nunique()] * len(PRODUCT_COLS),
    }).sort_values("average_spending_per_responder", ascending=False)
    save_result(out, folder, 8, "Which product categories have the highest spending among latest-campaign responders?", response_products)


# -----------------------------------------------------------------------------
# SECTION 4 - SALES CHANNEL & PURCHASE BEHAVIOUR
# -----------------------------------------------------------------------------


def section_4(df: pd.DataFrame, out: Path) -> None:
    folder = "section_04_sales_channels"
    print_section("SECTION 4 - SALES CHANNEL & PURCHASE BEHAVIOUR")

    # Q1. Which sales channel has the highest total purchase volume?
    channel_totals = df[CHANNEL_COLS].sum().rename_axis("channel_column").reset_index(name="total_purchases")
    channel_totals["sales_channel"] = channel_totals["channel_column"].map(CHANNEL_LABELS)
    channel_totals = channel_totals.sort_values("total_purchases", ascending=False)
    save_result(out, folder, 1, "Which sales channel has the highest total purchase volume?", channel_totals)

    # Q2. What is the percentage contribution of each sales channel?
    channel_share = channel_totals.copy()
    channel_share["purchase_share_pct"] = channel_share["total_purchases"] / channel_share["total_purchases"].sum() * 100
    save_result(out, folder, 2, "What is the percentage contribution of each sales channel to total purchases?", channel_share)

    # Q3. Which customer spending segment prefers Web over Store purchases?
    segment_channel = df.groupby("spending_segment", dropna=False).agg(
        customers=("id", "nunique"), avg_web_purchases=("numwebpurchases", "mean"),
        avg_catalog_purchases=("numcatalogpurchases", "mean"), avg_store_purchases=("numstorepurchases", "mean")
    ).reset_index()
    segment_channel["web_vs_store_preference"] = np.where(
        segment_channel["avg_web_purchases"] > segment_channel["avg_store_purchases"],
        "Web higher", "Store equal or higher"
    )
    save_result(out, folder, 3, "Which customer spending segments prefer Web over Store purchases?", segment_channel)

    # Q4. Which country has the highest Web purchase activity?
    country_web = df.groupby("country").agg(
        customers=("id", "nunique"), total_web_purchases=("numwebpurchases", "sum"),
        avg_web_purchases_per_customer=("numwebpurchases", "mean")
    ).reset_index().sort_values("total_web_purchases", ascending=False)
    save_result(out, folder, 4, "Which country has the highest Web purchase activity?", country_web)

    # Q5. How does website visit frequency relate to Web purchase activity?
    visits_corr = pd.DataFrame([{
        "pearson_web_visits_vs_web_purchases": safe_corr(df, "numwebvisitsmonth", "numwebpurchases", "pearson"),
        "spearman_web_visits_vs_web_purchases": safe_corr(df, "numwebvisitsmonth", "numwebpurchases", "spearman"),
        "note": "Visits are for the last month; the purchase count period is not specified in the dictionary. Do not call this a conversion rate.",
    }])
    visits_bins = df.assign(visit_band=pd.cut(
        df["numwebvisitsmonth"], bins=[-1, 2, 5, 8, 50], labels=["0-2 visits", "3-5 visits", "6-8 visits", "9+ visits"]
    )).groupby("visit_band", observed=False).agg(
        customers=("id", "nunique"), avg_web_purchases=("numwebpurchases", "mean"),
        total_web_purchases=("numwebpurchases", "sum")
    ).reset_index()
    visits_corr.insert(0, "result_type", "correlation")
    visits_bins.insert(0, "result_type", "visit_band_summary")
    save_result(out, folder, 5, "How does website visit frequency relate to Web purchase activity?", pd.concat([visits_corr, visits_bins], ignore_index=True, sort=False))

    # Q6. Which customer demographics contribute most to Catalog purchases?
    education_catalog = df.groupby("education").agg(
        customers=("id", "nunique"), total_catalog_purchases=("numcatalogpurchases", "sum"),
        average_catalog_purchases=("numcatalogpurchases", "mean")
    ).reset_index().sort_values("total_catalog_purchases", ascending=False)
    marital_catalog = df.groupby("marital_segment").agg(
        customers=("id", "nunique"), total_catalog_purchases=("numcatalogpurchases", "sum"),
        average_catalog_purchases=("numcatalogpurchases", "mean")
    ).reset_index().sort_values("total_catalog_purchases", ascending=False)
    education_catalog.insert(0, "dimension", "education")
    education_catalog = education_catalog.rename(columns={"education": "segment"})
    marital_catalog.insert(0, "dimension", "marital_segment")
    marital_catalog = marital_catalog.rename(columns={"marital_segment": "segment"})
    save_result(out, folder, 6, "Which education and marital-status demographics contribute most to Catalog purchases?", pd.concat([education_catalog, marital_catalog], ignore_index=True))

    # Q7. Which customers are more likely to make deal-based purchases?
    deal_by_income = df.groupby("income_band", dropna=False).agg(
        customers=("id", "nunique"), avg_deal_purchases=("numdealspurchases", "mean"),
        pct_with_any_deal=("numdealspurchases", lambda s: (s > 0).mean() * 100)
    ).reset_index()
    deal_by_age = df[df["age_group"] != "Review Age"].groupby("age_group", observed=False).agg(
        customers=("id", "nunique"), avg_deal_purchases=("numdealspurchases", "mean"),
        pct_with_any_deal=("numdealspurchases", lambda s: (s > 0).mean() * 100)
    ).reset_index()
    deal_by_income.insert(0, "dimension", "income_band")
    deal_by_income = deal_by_income.rename(columns={"income_band": "segment"})
    deal_by_age.insert(0, "dimension", "age_group")
    deal_by_age = deal_by_age.rename(columns={"age_group": "segment"})
    save_result(out, folder, 7, "Which income and age groups show stronger deal-based purchasing behaviour?", pd.concat([deal_by_income, deal_by_age], ignore_index=True))

    # Q8. How does deal purchasing relate to total customer spending?
    deal_corr = pd.DataFrame([{
        "pearson_deal_purchases_vs_spending": safe_corr(df, "numdealspurchases", "total_spending", "pearson"),
        "spearman_deal_purchases_vs_spending": safe_corr(df, "numdealspurchases", "total_spending", "spearman"),
        "note": "Association only; it does not establish that discounts cause higher or lower spending.",
    }])
    deal_band = df.assign(deal_purchase_band=pd.cut(
        df["numdealspurchases"], bins=[-1, 0, 2, 5, 100], labels=["0", "1-2", "3-5", "6+"]
    )).groupby("deal_purchase_band", observed=False).agg(
        customers=("id", "nunique"), avg_total_spending=("total_spending", "mean"),
        median_total_spending=("total_spending", "median")
    ).reset_index()
    deal_corr.insert(0, "result_type", "correlation")
    deal_band.insert(0, "result_type", "deal_band_summary")
    save_result(out, folder, 8, "How does deal-based purchasing relate to total customer spending?", pd.concat([deal_corr, deal_band], ignore_index=True, sort=False))


# -----------------------------------------------------------------------------
# SECTION 5 - MARKETING CAMPAIGN PERFORMANCE
# -----------------------------------------------------------------------------


def section_5(df: pd.DataFrame, out: Path) -> None:
    folder = "section_05_campaign_performance"
    print_section("SECTION 5 - MARKETING CAMPAIGN PERFORMANCE")

    # Q1 and Q2. Campaign acceptance counts and rates.
    campaign_table = pd.DataFrame({
        "campaign": [f"Campaign {i}" for i in [1, 2, 3, 4, 5]],
        "campaign_column": CAMPAIGN_COLS,
        "accepted_customers": [int(df[c].sum()) for c in CAMPAIGN_COLS],
        "acceptance_rate_pct": [df[c].mean() * 100 for c in CAMPAIGN_COLS],
    }).sort_values("accepted_customers", ascending=False)
    save_result(out, folder, 1, "Which marketing campaign received the highest customer acceptance?", campaign_table)
    save_result(out, folder, 2, "What is the acceptance rate of each marketing campaign?", campaign_table)

    # Q3. How many customers accepted multiple campaigns?
    accepted_distribution = df["total_campaigns_accepted"].value_counts().sort_index().rename_axis("number_of_previous_campaigns_accepted").reset_index(name="customers")
    accepted_distribution["customer_share_pct"] = accepted_distribution["customers"] / len(df) * 100
    accepted_distribution["multiple_campaign_acceptors"] = accepted_distribution["number_of_previous_campaigns_accepted"] >= 2
    save_result(out, folder, 3, "How many customers accepted multiple previous marketing campaigns?", accepted_distribution)

    # Q4. Which spending segment has the highest previous campaign acceptance rate?
    segment_acceptance = df.groupby("spending_segment", dropna=False).agg(
        customers=("id", "nunique"), accepted_any=("accepted_any_campaign", "sum"),
        acceptance_rate_pct=("accepted_any_campaign", lambda s: s.mean() * 100),
        average_campaigns_accepted=("total_campaigns_accepted", "mean")
    ).reset_index().sort_values("acceptance_rate_pct", ascending=False)
    save_result(out, folder, 4, "Which customer spending segment has the highest previous campaign acceptance rate?", segment_acceptance)

    # Q5. Does household income relate to campaign acceptance?
    income_campaign = df.groupby("income_band", dropna=False).agg(
        customers=("id", "nunique"), previous_campaign_acceptance_rate_pct=("accepted_any_campaign", lambda s: s.mean() * 100),
        latest_response_rate_pct=("response", lambda s: s.mean() * 100),
        average_campaigns_accepted=("total_campaigns_accepted", "mean")
    ).reset_index()
    income_corr = pd.DataFrame([{
        "pearson_income_vs_campaigns_accepted": safe_corr(df, "income_clean", "total_campaigns_accepted", "pearson"),
        "spearman_income_vs_campaigns_accepted": safe_corr(df, "income_clean", "total_campaigns_accepted", "spearman"),
        "pearson_income_vs_latest_response": safe_corr(df, "income_clean", "response", "pearson"),
        "spearman_income_vs_latest_response": safe_corr(df, "income_clean", "response", "spearman"),
    }])
    income_campaign.insert(0, "result_type", "income_band_summary")
    income_corr.insert(0, "result_type", "correlation")
    save_result(out, folder, 5, "Does household income relate to campaign acceptance and latest response?", pd.concat([income_corr, income_campaign], ignore_index=True, sort=False))

    # Q6. Which country has the highest previous campaign acceptance percentage?
    country_campaign = df.groupby("country").agg(
        customers=("id", "nunique"), accepted_any=("accepted_any_campaign", "sum"),
        acceptance_rate_pct=("accepted_any_campaign", lambda s: s.mean() * 100)
    ).reset_index().sort_values("acceptance_rate_pct", ascending=False)
    save_result(out, folder, 6, "Which country has the highest previous campaign acceptance percentage?", country_campaign)

    # Q7. Are previous campaign acceptors more likely to respond to the latest campaign?
    history_response = df.groupby("total_campaigns_accepted").agg(
        customers=("id", "nunique"), latest_campaign_responders=("response", "sum"),
        latest_response_rate_pct=("response", lambda s: s.mean() * 100)
    ).reset_index().sort_values("total_campaigns_accepted")
    save_result(out, folder, 7, "Are customers who accepted more previous campaigns more likely to respond to the latest campaign?", history_response)

    # Q8. Which education and age groups have the highest latest-campaign response rate?
    education_response = df.groupby("education").agg(
        customers=("id", "nunique"), responders=("response", "sum"), response_rate_pct=("response", lambda s: s.mean() * 100)
    ).reset_index()
    education_response.insert(0, "dimension", "education")
    education_response = education_response.rename(columns={"education": "segment"})
    age_response = df[df["age_group"] != "Review Age"].groupby("age_group", observed=False).agg(
        customers=("id", "nunique"), responders=("response", "sum"), response_rate_pct=("response", lambda s: s.mean() * 100)
    ).reset_index()
    age_response.insert(0, "dimension", "age_group")
    age_response = age_response.rename(columns={"age_group": "segment"})
    save_result(out, folder, 8, "Which education and age groups have the highest latest-campaign response rate?", pd.concat([education_response, age_response], ignore_index=True))


# -----------------------------------------------------------------------------
# SECTION 6 - CUSTOMER ENGAGEMENT & RECENCY
# -----------------------------------------------------------------------------


def section_6(df: pd.DataFrame, out: Path) -> None:
    folder = "section_06_customer_engagement"
    print_section("SECTION 6 - CUSTOMER ENGAGEMENT & RECENCY")

    # Q1. What is the distribution across recency groups?
    recency_distribution = df["recency_segment"].value_counts(dropna=False).rename_axis("recency_segment").reset_index(name="customers")
    recency_distribution["customer_share_pct"] = recency_distribution["customers"] / len(df) * 100
    save_result(out, folder, 1, "What is the distribution of customers across recency groups?", recency_distribution)

    # Q2. How many customers have not purchased in the last 60 days?
    over_60 = df[df["recency"] > 60]
    save_result(out, folder, 2, "How many customers have not purchased in the last 60 days?", {
        "customers_with_recency_over_60_days": over_60["id"].nunique(),
        "total_customers": df["id"].nunique(),
        "share_pct": over_60["id"].nunique() / df["id"].nunique() * 100 if df["id"].nunique() else np.nan,
    })

    # Q3. Which recency segment contributes the highest total customer spending?
    recency_spend = df.groupby("recency_segment", dropna=False).agg(
        customers=("id", "nunique"), total_spending=("total_spending", "sum"),
        average_spending=("total_spending", "mean")
    ).reset_index().sort_values("total_spending", ascending=False)
    save_result(out, folder, 3, "Which recency segment contributes the highest total customer spending?", recency_spend)

    # Q4. How does purchase frequency vary across recency segments?
    recency_purchases = df.groupby("recency_segment", dropna=False).agg(
        customers=("id", "nunique"), average_total_purchases=("total_purchases", "mean"),
        median_total_purchases=("total_purchases", "median"), total_purchases=("total_purchases", "sum")
    ).reset_index().sort_values("average_total_purchases", ascending=False)
    save_result(out, folder, 4, "How does purchase frequency vary across recency segments?", recency_purchases)

    # Q5. Which segment has the highest average recency?
    recency_avg = df.groupby("recency_segment", dropna=False).agg(
        customers=("id", "nunique"), average_recency_days=("recency", "mean"), median_recency_days=("recency", "median")
    ).reset_index().sort_values("average_recency_days", ascending=False)
    save_result(out, folder, 5, "Which recency segment has the highest average recency?", recency_avg)

    # Q6. Do customers with higher recency show lower latest-campaign response rates?
    recency_response = df.groupby("recency_segment", dropna=False).agg(
        customers=("id", "nunique"), latest_campaign_response_rate_pct=("response", lambda s: s.mean() * 100),
        average_recency_days=("recency", "mean")
    ).reset_index().sort_values("average_recency_days")
    recency_corr = pd.DataFrame([{
        "spearman_recency_vs_latest_response": safe_corr(df, "recency", "response", "spearman"),
        "note": "A negative association would mean higher recency tends to accompany a lower response indicator; this is not causal proof.",
    }])
    recency_response.insert(0, "result_type", "recency_segment_summary")
    recency_corr.insert(0, "result_type", "correlation")
    save_result(out, folder, 6, "Do customers with higher recency show lower latest-campaign response rates?", pd.concat([recency_corr, recency_response], ignore_index=True, sort=False))

    # Q7. Which countries have the highest average recency?
    country_recency = df.groupby("country").agg(
        customers=("id", "nunique"), average_recency_days=("recency", "mean"),
        median_recency_days=("recency", "median")
    ).reset_index().sort_values("average_recency_days", ascending=False)
    save_result(out, folder, 7, "Which countries have customers with higher average recency?", country_recency)

    # Q8. Which high-spending customers have not purchased recently?
    high_spend_threshold = df["total_spending"].quantile(0.75)
    high_spend_inactive = df[(df["total_spending"] >= high_spend_threshold) & (df["recency"] > 60)].copy()
    cols = ["id", "country", "total_spending", "recency", "spending_segment", "response"]
    high_spend_inactive = high_spend_inactive[cols].sort_values(["total_spending", "recency"], ascending=[False, False])
    save_result(out, folder, 8, "Which high-spending customers have not purchased recently? (Top-quartile spending and recency > 60 days)", high_spend_inactive)


# -----------------------------------------------------------------------------
# SECTION 7 - CUSTOMER SEGMENTATION & TARGETING
# -----------------------------------------------------------------------------


def section_7(df: pd.DataFrame, out: Path) -> None:
    folder = "section_07_customer_segmentation"
    print_section("SECTION 7 - CUSTOMER SEGMENTATION & TARGETING")

    # Q1. Who are the top 10% highest-spending customers?
    top_n = max(1, math.ceil(len(df) * 0.10))
    top_customers = df.nlargest(top_n, "total_spending")[
        ["id", "country", "total_spending", "total_purchases", "recency", "spending_segment", "response"]
    ].sort_values("total_spending", ascending=False)
    save_result(out, folder, 1, f"Who are the top 10% highest-spending customers? (Top {top_n} rows)", top_customers)

    # Q2. Which spending segment contributes the largest share of total spending?
    segment_contribution = df.groupby("spending_segment", dropna=False).agg(
        customers=("id", "nunique"), total_spending=("total_spending", "sum"),
        average_spending=("total_spending", "mean")
    ).reset_index()
    segment_contribution["spending_contribution_pct"] = segment_contribution["total_spending"] / df["total_spending"].sum() * 100
    segment_contribution = segment_contribution.sort_values("spending_contribution_pct", ascending=False)
    save_result(out, folder, 2, "Which customer spending segment contributes the largest share of total spending?", segment_contribution)

    # Q3. Which customers have high spending but high recency?
    high_spend_threshold = df["total_spending"].quantile(0.75)
    high_recency_customers = df[(df["total_spending"] >= high_spend_threshold) & (df["recency"] > 60)][
        ["id", "country", "total_spending", "recency", "total_purchases", "response"]
    ].sort_values(["total_spending", "recency"], ascending=[False, False])
    save_result(out, folder, 3, "Which customers have high spending but have not purchased recently?", high_recency_customers)

    # Q4. Which customers have low spending but relatively high purchase activity?
    low_spend_threshold = df["total_spending"].quantile(0.25)
    high_purchase_threshold = df["total_purchases"].quantile(0.75)
    growth_customers = df[(df["total_spending"] <= low_spend_threshold) & (df["total_purchases"] >= high_purchase_threshold)][
        ["id", "country", "total_spending", "total_purchases", "recency", "spending_segment"]
    ].sort_values("total_purchases", ascending=False)
    save_result(out, folder, 4, "Which customers have low spending but relatively high purchase activity?", growth_customers)

    # Q5. Which customers show strong deal-based purchasing behaviour?
    deal_threshold = df["numdealspurchases"].quantile(0.75)
    deal_sensitive = df[df["numdealspurchases"] >= deal_threshold][
        ["id", "country", "numdealspurchases", "total_spending", "spending_segment", "income_band"]
    ].sort_values("numdealspurchases", ascending=False)
    save_result(out, folder, 5, f"Which customers show strong deal-based purchasing behaviour? (Deal purchases >= {deal_threshold:.2f}, top quartile threshold)", deal_sensitive)

    # Q6. Which customers accepted multiple previous marketing campaigns?
    multi_acceptors = df[df["total_campaigns_accepted"] >= 2][
        ["id", "country", "total_campaigns_accepted", "total_spending", "recency", "response"]
    ].sort_values("total_campaigns_accepted", ascending=False)
    save_result(out, folder, 6, "Which customers accepted two or more previous marketing campaigns?", multi_acceptors)

    # Q7. Which product categories are preferred by each spending segment?
    segment_products = df.groupby("spending_segment", dropna=False)[PRODUCT_COLS].mean().reset_index()
    segment_products = segment_products.rename(columns=PRODUCT_LABELS)
    renamed_cols = [PRODUCT_LABELS[c] for c in PRODUCT_COLS]
    segment_products["top_product_by_average_spending"] = segment_products[renamed_cols].idxmax(axis=1)
    save_result(out, folder, 7, "Which product categories have the highest average spending within each spending segment?", segment_products)

    # Q8. Which customer segments should be prioritized for future marketing campaigns?
    spend_q75 = df["total_spending"].quantile(0.75)
    spend_q25 = df["total_spending"].quantile(0.25)
    purchase_q75 = df["total_purchases"].quantile(0.75)
    deal_q75 = df["numdealspurchases"].quantile(0.75)

    def targeting_action(row: pd.Series) -> str:
        if row["total_spending"] >= spend_q75 and row["recency"] > 60:
            return "High-spend re-engagement"
        if row["total_spending"] >= spend_q75 and row["accepted_any_campaign"] == 1:
            return "High-value campaign audience"
        if row["total_spending"] <= spend_q25 and row["total_purchases"] >= purchase_q75:
            return "Purchase-growth / upsell candidate"
        if row["numdealspurchases"] >= deal_q75:
            return "Deal-led promotion candidate"
        return "General nurture"

    target = df.copy()
    target["targeting_action"] = target.apply(targeting_action, axis=1)
    priority_table = target.groupby("targeting_action").agg(
        customers=("id", "nunique"), average_spending=("total_spending", "mean"),
        average_purchases=("total_purchases", "mean"), average_recency=("recency", "mean"),
        latest_response_rate_pct=("response", lambda s: s.mean() * 100),
        previous_campaign_acceptance_rate_pct=("accepted_any_campaign", lambda s: s.mean() * 100)
    ).reset_index().sort_values("customers", ascending=False)
    priority_table["rule_note"] = "Rule-based audience suggestion; validate with campaign cost, capacity and testing before execution."
    save_result(out, folder, 8, "Which customer groups are suggested for future marketing targeting? (Transparent rule-based segments)", priority_table)


# -----------------------------------------------------------------------------
# SECTION 8 - CUSTOMER SATISFACTION & COMPLAINT ANALYSIS
# -----------------------------------------------------------------------------


def section_8(df: pd.DataFrame, out: Path) -> None:
    folder = "section_08_customer_complaints"
    print_section("SECTION 8 - CUSTOMER SATISFACTION & COMPLAINT ANALYSIS")

    # Q1. What is the total number of customers who raised complaints?
    complaint_count = int(df["complain"].sum())
    save_result(out, folder, 1, "What is the total number of customers who raised complaints?", {
        "customers_with_complaints": complaint_count,
        "total_customers": df["id"].nunique(),
    })

    # Q2. What is the overall customer complaint rate?
    save_result(out, folder, 2, "What is the overall customer complaint rate?", {
        "complaint_rate_pct": df["complain"].mean() * 100,
        "complaint_count": complaint_count,
        "customer_count": df["id"].nunique(),
    })

    # Q3. Which country has the highest customer complaint rate?
    country_complaints = df.groupby("country").agg(
        customers=("id", "nunique"), complaints=("complain", "sum"),
        complaint_rate_pct=("complain", lambda s: s.mean() * 100)
    ).reset_index().sort_values("complaint_rate_pct", ascending=False)
    save_result(out, folder, 3, "Which country has the highest customer complaint rate? (Check denominator due to small counts)", country_complaints)

    # Q4. Do high-spending customers raise more complaints than other customers?
    threshold = df["total_spending"].quantile(0.75)
    spend_group = np.where(df["total_spending"] >= threshold, "Top-quartile spending", "Other customers")
    complaint_spend = df.assign(spending_comparison_group=spend_group).groupby("spending_comparison_group").agg(
        customers=("id", "nunique"), complaints=("complain", "sum"),
        complaint_rate_pct=("complain", lambda s: s.mean() * 100),
        average_spending=("total_spending", "mean")
    ).reset_index()
    save_result(out, folder, 4, "Do top-quartile spending customers have a different complaint rate from other customers?", complaint_spend)

    # Q5. Is there a relationship between recency and complaints?
    recency_complaint = df.groupby("complain").agg(
        customers=("id", "nunique"), average_recency=("recency", "mean"),
        median_recency=("recency", "median"), average_spending=("total_spending", "mean")
    ).reset_index()
    corr = pd.DataFrame([{
        "spearman_recency_vs_complaint": safe_corr(df, "recency", "complain", "spearman"),
        "note": "Complaint is a binary indicator for the last two years; correlation is descriptive only.",
    }])
    recency_complaint.insert(0, "result_type", "complaint_group_summary")
    corr.insert(0, "result_type", "correlation")
    save_result(out, folder, 5, "Is there a relationship between customer recency and complaints?", pd.concat([corr, recency_complaint], ignore_index=True, sort=False))

    # Q6. Do latest-campaign responders have different complaint patterns?
    response_complaint = df.groupby("response").agg(
        customers=("id", "nunique"), complaints=("complain", "sum"),
        complaint_rate_pct=("complain", lambda s: s.mean() * 100)
    ).reset_index()
    response_complaint["response_label"] = response_complaint["response"].map({0: "Did not respond", 1: "Responded"})
    save_result(out, folder, 6, "Do latest-campaign responders have different complaint patterns?", response_complaint)

    # Q7. Which education or marital-status segments have more complaints?
    education_complaint = df.groupby("education").agg(
        customers=("id", "nunique"), complaints=("complain", "sum"), complaint_rate_pct=("complain", lambda s: s.mean() * 100)
    ).reset_index()
    education_complaint.insert(0, "dimension", "education")
    education_complaint = education_complaint.rename(columns={"education": "segment"})
    marital_complaint = df.groupby("marital_segment").agg(
        customers=("id", "nunique"), complaints=("complain", "sum"), complaint_rate_pct=("complain", lambda s: s.mean() * 100)
    ).reset_index()
    marital_complaint.insert(0, "dimension", "marital_segment")
    marital_complaint = marital_complaint.rename(columns={"marital_segment": "segment"})
    save_result(out, folder, 7, "Which education and marital-status segments have more complaints?", pd.concat([education_complaint, marital_complaint], ignore_index=True))

    # Q8. Which product categories contribute the highest spending among complainants?
    complainants = df[df["complain"] == 1]
    complaint_products = pd.DataFrame({
        "product_category": [PRODUCT_LABELS[c] for c in PRODUCT_COLS],
        "total_spending_by_complainants": [complainants[c].sum() for c in PRODUCT_COLS],
        "average_spending_per_complainant": [complainants[c].mean() for c in PRODUCT_COLS],
        "complainant_count": [complainants["id"].nunique()] * len(PRODUCT_COLS),
    }).sort_values("total_spending_by_complainants", ascending=False)
    save_result(out, folder, 8, "Which product categories contribute the most spending among customers who complained?", complaint_products)


# -----------------------------------------------------------------------------
# SECTION 9 - CUSTOMER ACQUISITION / REGISTRATION COHORT ANALYSIS
# -----------------------------------------------------------------------------


def section_9(df: pd.DataFrame, out: Path) -> None:
    folder = "section_09_registration_cohorts"
    print_section("SECTION 9 - CUSTOMER REGISTRATION & COHORT ANALYSIS")
    dated = df.dropna(subset=["dt_customer"]).copy()
    dated["registration_year"] = dated["dt_customer"].dt.year
    dated["registration_month_num"] = dated["dt_customer"].dt.month
    dated["registration_month"] = dated["dt_customer"].dt.month_name()

    # Q1. How many customers registered during each year?
    annual = dated.groupby("registration_year").agg(customers=("id", "nunique")).reset_index()
    annual["registration_share_pct"] = annual["customers"] / annual["customers"].sum() * 100
    save_result(out, folder, 1, "How many customers registered during each year?", annual)

    # Q2. Which month recorded the highest number of registrations?
    monthly = dated.groupby(["registration_month_num", "registration_month"]).agg(
        registrations=("id", "nunique")
    ).reset_index().sort_values("registration_month_num")
    monthly["share_pct"] = monthly["registrations"] / monthly["registrations"].sum() * 100
    save_result(out, folder, 2, "Which month recorded the highest number of customer registrations across all years?", monthly)

    # Q3. Which registration cohort contributes the highest total customer spending?
    cohort_spending = dated.groupby("registration_year").agg(
        customers=("id", "nunique"), total_spending=("total_spending", "sum"),
        average_spending=("total_spending", "mean")
    ).reset_index().sort_values("total_spending", ascending=False)
    save_result(out, folder, 3, "Which registration-year cohort contributes the highest total customer spending?", cohort_spending)

    # Q4. Do registration cohorts show different purchasing behaviours?
    cohort_purchase = dated.groupby("registration_year").agg(
        customers=("id", "nunique"), average_total_purchases=("total_purchases", "mean"),
        average_web_purchases=("numwebpurchases", "mean"),
        average_catalog_purchases=("numcatalogpurchases", "mean"),
        average_store_purchases=("numstorepurchases", "mean"),
        average_total_spending=("total_spending", "mean")
    ).reset_index()
    save_result(out, folder, 4, "Do customers from different registration cohorts show different purchasing behaviours?", cohort_purchase)

    # Q5. Which registration cohort has the highest campaign acceptance?
    cohort_campaign = dated.groupby("registration_year").agg(
        customers=("id", "nunique"), previous_campaign_acceptance_rate_pct=("accepted_any_campaign", lambda s: s.mean() * 100),
        latest_campaign_response_rate_pct=("response", lambda s: s.mean() * 100),
        average_campaigns_accepted=("total_campaigns_accepted", "mean")
    ).reset_index().sort_values("previous_campaign_acceptance_rate_pct", ascending=False)
    save_result(out, folder, 5, "Which registration cohort has the highest campaign acceptance?", cohort_campaign)

    # Q6. How does customer recency vary across registration cohorts?
    cohort_recency = dated.groupby("registration_year").agg(
        customers=("id", "nunique"), average_recency_days=("recency", "mean"),
        median_recency_days=("recency", "median")
    ).reset_index().sort_values("average_recency_days", ascending=False)
    save_result(out, folder, 6, "How does customer recency vary across registration cohorts?", cohort_recency)

    # Q7. Which countries contributed the most registrations over time?
    country_cohort = dated.pivot_table(
        index="country", columns="registration_year", values="id", aggfunc="nunique", fill_value=0
    ).reset_index()
    save_result(out, folder, 7, "Which countries contributed the most customer registrations over time?", country_cohort)

    # Q8. Do newer and older registration cohorts prefer different purchase channels?
    cohort_channels = dated.groupby("registration_year").agg(
        customers=("id", "nunique"), average_web_purchases=("numwebpurchases", "mean"),
        average_catalog_purchases=("numcatalogpurchases", "mean"),
        average_store_purchases=("numstorepurchases", "mean")
    ).reset_index()
    avg_cols = ["average_web_purchases", "average_catalog_purchases", "average_store_purchases"]
    label_map = {
        "average_web_purchases": "Web",
        "average_catalog_purchases": "Catalog",
        "average_store_purchases": "Store",
    }
    cohort_channels["highest_average_channel"] = cohort_channels[avg_cols].idxmax(axis=1).map(label_map)
    save_result(out, folder, 8, "Do registration cohorts show different purchase-channel preferences?", cohort_channels)


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Answer all 72 Marketing Analytics business questions.")
    parser.add_argument(
        "--input",
        default=None,
        help='Path to marketing_cleaned.csv (for example: "Cleaned Data/marketing_cleaned.csv")',
    )
    parser.add_argument(
        "--output",
        default="analysis_outputs",
        help="Folder where question-wise CSV results will be saved.",
    )
    args = parser.parse_args()

    input_file = find_input_file(args.input)
    output_root = Path(args.output).expanduser()
    if not output_root.is_absolute():
        output_root = Path(__file__).resolve().parent / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Input file : {input_file}")
    print(f"Output dir : {output_root.resolve()}")

    df = load_and_prepare(input_file)
    print(f"Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]:,} columns")
    print(f"Unique customers: {df['id'].nunique():,}")
    print(f"Missing values in income_clean: {df['income_clean'].isna().sum():,}")
    print(f"Age rows requiring review (age outside 18-100): {df['age_review_flag'].sum():,}")

    # Execute all nine analytical sections.
    section_1(df, output_root)
    section_2(df, output_root)
    section_3(df, output_root)
    section_4(df, output_root)
    section_5(df, output_root)
    section_6(df, output_root)
    section_7(df, output_root)
    section_8(df, output_root)
    section_9(df, output_root)

    # Save a copy of the prepared analytical data with the derived helper fields.
    df.to_csv(output_root / "marketing_analysis_prepared_data.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 100)
    print("ANALYSIS COMPLETED")
    print(f"All question-wise results have been saved under: {output_root.resolve()}")
    print("There are 9 section folders, with up to 8 CSV answer files in each section.")
    print("Review the notes in the code before presenting correlations or targeting suggestions as business conclusions.")
    print("=" * 100)


if __name__ == "__main__":
    main()
