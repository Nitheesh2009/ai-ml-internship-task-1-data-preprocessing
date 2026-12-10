"""
Task 1: Data Cleaning & Preprocessing (Titanic dataset)

Steps:
1. Import the dataset and explore basic info (nulls, data types)
2. Handle missing values (median / mode / drop)
3. Encode categorical features
4. Remove outliers (boxplots + IQR rule)
5. Standardize numerical features
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

sns.set_theme(style="whitegrid")

# ------------------------------------------------------------------
# 1. Import the dataset and explore basic info
# ------------------------------------------------------------------
df = pd.read_csv("Titanic-Dataset.csv")

print("=== Shape (rows, columns) ===")
print(df.shape)
print("\n=== Data types ===")
print(df.dtypes)
print("\n=== Missing values per column ===")
print(df.isnull().sum())
print("\n=== Summary statistics ===")
print(df.describe())

# ------------------------------------------------------------------
# 2. Handle missing values
# ------------------------------------------------------------------
# Cabin: ~77% missing, too little information -> drop the column
df = df.drop(columns=["Cabin"])

# Age: numerical -> fill with the median (robust to outliers)
df["Age"] = df["Age"].fillna(df["Age"].median())

# Embarked: categorical -> fill with the mode (most common value)
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# PassengerId, Name, Ticket are identifiers that do not help prediction
df = df.drop(columns=["PassengerId", "Name", "Ticket"])

print("\n=== Missing values after cleaning ===")
print(df.isnull().sum())

# ------------------------------------------------------------------
# 3. Convert categorical features into numerical features
# ------------------------------------------------------------------
# Sex has two values -> label encoding (male = 0, female = 1)
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})

# Embarked has three values with no order -> one-hot encoding
df = pd.get_dummies(df, columns=["Embarked"], drop_first=True, dtype=int)

print("\n=== Columns after encoding ===")
print(list(df.columns))

# ------------------------------------------------------------------
# 4. Visualize outliers with boxplots and remove them
# ------------------------------------------------------------------
outlier_cols = ["Age", "Fare"]

def draw_boxplots(data, title, filename):
    fig, axes = plt.subplots(1, len(outlier_cols), figsize=(9, 4))
    for ax, col in zip(axes, outlier_cols):
        sns.boxplot(y=data[col], ax=ax, color="#9e9e9e")
        ax.set_title(col)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()

draw_boxplots(df, "Boxplots BEFORE outlier removal", "images/boxplots_before.png")

rows_before = len(df)
for col in outlier_cols:
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df = df[(df[col] >= lower) & (df[col] <= upper)]

print(f"\nRows before outlier removal: {rows_before}")
print(f"Rows after outlier removal:  {len(df)}")
print(f"Rows removed:                {rows_before - len(df)}")

draw_boxplots(df, "Boxplots AFTER outlier removal", "images/boxplots_after.png")

# ------------------------------------------------------------------
# 5. Standardize numerical features (mean = 0, std = 1)
# ------------------------------------------------------------------
scale_cols = ["Age", "Fare", "SibSp", "Parch"]
scaler = StandardScaler()
df[scale_cols] = scaler.fit_transform(df[scale_cols])

print("\n=== Scaled columns (mean should be ~0, std ~1) ===")
print(df[scale_cols].describe().loc[["mean", "std"]].round(3))

# ------------------------------------------------------------------
# Save the cleaned dataset
# ------------------------------------------------------------------
df.to_csv("titanic_cleaned.csv", index=False)
print("\nCleaned dataset saved as titanic_cleaned.csv")
print("Final shape:", df.shape)
print(df.head())
