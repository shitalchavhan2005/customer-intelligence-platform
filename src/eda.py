
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/Telco-Customer-Churn.csv")

# 1. Dataset overview
print("\n========== DATASET OVERVIEW ==========")
print("Shape:", df.shape)

print("\nFirst 5 records:")
print(df.head())

# 2. Column information
print("\n========== COLUMN INFORMATION ==========")
print(df.info())

# 3. Statistical summary
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe(include="all"))

# 4. Missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 5. Duplicate records
print("\n========== DUPLICATE RECORDS ==========")
print("Duplicates:", df.duplicated().sum())

# 6. Churn distribution
print("\n========== CHURN DISTRIBUTION ==========")
print(df["Churn"].value_counts())

print("\nChurn percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# 7. Visualize churn distribution
sns.countplot(data=df, x="Churn")
plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.show()
