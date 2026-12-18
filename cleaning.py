import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("marketing_data.csv")

# Load data dictionary
dictionary = pd.read_csv("marketing_data_dictionary.csv")

# Check first five rows
print(df.head())

# Number of rows and columns
print(df.shape)

# Column names
print(df.columns)

# Data types
print(df.dtypes)

# Dataset information
df.info()

missing_values = df.isnull().sum()

print(missing_values)

#Missing Percentage:

missing_percentage = (
    df.isnull().sum() / len(df)
) * 100

print(missing_percentage)



missing_income = df[df[" Income "].isnull()]

print(missing_income)


df["Income_Missing_Flag"] = (
    df[" Income "].isnull()
).astype(int)

median_income = df[" Income "].median()

df["Income_Clean"] = (
    df[" Income "].fillna(median_income)
)


# Full duplicate rows
print(df.duplicated().sum())


print(df["ID"].duplicated().sum())


df["Dt_Customer"] = pd.to_datetime(
    df["Dt_Customer"],
    errors="coerce"
)

print(df["Dt_Customer"].dtype)


df.columns = (
    df.columns
    .str.strip()
    .str.replace(" ", "_")
    .str.lower()
)

print(df.columns.tolist())


categorical_columns = [
    "education",
    "marital_status",
    "country"
]

for col in categorical_columns:

    print(f"\nColumn: {col}")

    print(df[col].unique())

    print(df[col].value_counts())

    marital_mapping = {
        "YOLO": "Other",
        "Absurd": "Other",
        "Alone": "Other"
    }

    df["marital_segment"] = (
        df["marital_status"]
        .replace(marital_mapping)
    )

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    print(df[numeric_columns].describe())

    Q1 = df["income"].quantile(0.25)

    Q3 = df["income"].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR

    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df["income"] < lower_bound) |
        (df["income"] > upper_bound)
        ]

    print(outliers)

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns

    for col in numeric_columns:
        negative_count = (df[col] < 0).sum()

        print(col, negative_count)

        binary_columns = [
            "acceptedcmp1",
            "acceptedcmp2",
            "acceptedcmp3",
            "acceptedcmp4",
            "acceptedcmp5",
            "response",
            "complain"
        ]

        for col in binary_columns:
            print(col, df[col].unique())

reference_date = pd.Timestamp("2014-06-30")

df["age"] = (reference_date.year - df["year_birth"])


df["age_review_flag"] = (
    ~df["age"].between(18, 100)
).astype(int)


spending_columns = [
    "mntwines",
    "mntfruits",
    "mntmeatproducts",
    "mntfishproducts",
    "mntsweetproducts",
    "mntgoldprods"
]

df["total_spending"] = (
    df[spending_columns].sum(axis=1)
)

purchase_columns = [
    "numwebpurchases",
    "numcatalogpurchases",
    "numstorepurchases"
]

df["total_purchases"] = (
    df[purchase_columns].sum(axis=1)
)

df["total_children"] = (
    df["kidhome"] + df["teenhome"]
)

campaign_columns = [
    "acceptedcmp1",
    "acceptedcmp2",
    "acceptedcmp3",
    "acceptedcmp4",
    "acceptedcmp5"
]

df["total_campaigns_accepted"] = (
    df[campaign_columns].sum(axis=1)
)

df["accepted_any_campaign"] = (
    df["total_campaigns_accepted"] > 0
).astype(int)


df["spending_segment"] = pd.qcut(
    df["total_spending"],
    q=4,
    labels=[
        "Low",
        "Medium",
        "High",
        "Premium"
    ],
    duplicates="drop"
)


conditions = [
    df["recency"].between(0, 30),
    df["recency"].between(31, 60),
    df["recency"].between(61, 90),
    df["recency"].between(91, 99)
]

labels = [
    "Recently Active",
    "Moderately Active",
    "Less Active",
    "Inactive Candidate"
]

df["recency_segment"] = np.select(
    conditions,
    labels,
    default="Review"
)

# Export cleaned dataset

df.to_csv("Cleaned Data/marketing_cleaned.csv", index=False)

print("Cleaned dataset successfully saved!")


