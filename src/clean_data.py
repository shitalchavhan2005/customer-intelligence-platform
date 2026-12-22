
import pandas as pd

# Load original dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Original Shape:", df.shape)

# 1. Remove unnecessary customer ID
df.drop("customerID", axis=1, inplace=True)

# 2. Convert TotalCharges to numeric
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# 3. Check missing values
print("\nMissing values before cleaning:")
print(df.isnull().sum())

# 4. Remove rows with missing TotalCharges
df.dropna(subset=["TotalCharges"], inplace=True)

# 5. Remove duplicate records
df.drop_duplicates(inplace=True)

# 6. Save cleaned dataset
df.to_csv("data/cleaned_customer_data.csv", index=False)

print("\nCleaning completed!")
print("Cleaned Shape:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

print("\nCleaned dataset saved successfully!")
