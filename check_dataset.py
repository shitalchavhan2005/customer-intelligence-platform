import pandas as pd

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# Display first five rows
print("\nFirst 5 Rows:")
print(df.head())

# Display dataset shape
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Display missing values
print("\nMissing Values:")
print(df.isnull().sum())