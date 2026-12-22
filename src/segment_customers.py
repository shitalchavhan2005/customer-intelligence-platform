
import pandas as pd
import joblib
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.metrics import silhouette_score

# ======================================
# 1. LOAD CLEANED DATASET
# ======================================

df = pd.read_csv("data/cleaned_customer_data.csv")

print("Dataset loaded:", df.shape)

# ======================================
# 2. SELECT FEATURES
# ======================================

features = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

X = df[features].copy()

print("\nSelected features:")
print(X.head())

# ======================================
# 3. CREATE K-MEANS PIPELINE
# ======================================

segment_model = Pipeline([
    ("scaler", StandardScaler()),
    ("kmeans", KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    ))
])

# ======================================
# 4. TRAIN MODEL
# ======================================

print("\nTraining K-Means model...")

segment_model.fit(X)

print("Segmentation completed!")

# ======================================
# 5. ASSIGN CUSTOMER SEGMENTS
# ======================================

df["Customer_Segment"] = segment_model.predict(X)

print("\nSegment distribution:")
print(df["Customer_Segment"].value_counts().sort_index())

# ======================================
# 6. ANALYZE SEGMENT PROFILES
# ======================================

profile = df.groupby("Customer_Segment").agg(
    Customer_Count=("Customer_Segment", "count"),
    Average_Tenure=("tenure", "mean"),
    Average_Monthly_Charges=("MonthlyCharges", "mean"),
    Average_Total_Charges=("TotalCharges", "mean")
).round(2)

print("\n========== CUSTOMER SEGMENT PROFILES ==========")
print(profile)

# ======================================
# 7. SILHOUETTE SCORE
# ======================================

labels = df["Customer_Segment"]

score = silhouette_score(
    segment_model.named_steps["scaler"].transform(X),
    labels
)

print("\nSilhouette Score:", round(score, 4))

# ======================================
# 8. SAVE MODEL AND RESULTS
# ======================================

os.makedirs("models", exist_ok=True)

joblib.dump(
    segment_model,
    "models/segment_model.pkl"
)

df.to_csv(
    "data/customer_segments.csv",
    index=False
)

profile.to_csv(
    "models/segment_profiles.csv"
)

print("\nModel saved: models/segment_model.pkl")
print("Segment data saved: data/customer_segments.csv")
print("Segment profiles saved: models/segment_profiles.csv")
