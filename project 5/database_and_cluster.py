import pandas as pd
import numpy as np
import os
import sqlite3
from sklearn.cluster import KMeans

# 1. Setup workspace directories
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "telecom_satisfaction_results.csv")

print("[INFO] Loading calculated scores from Task 4.2...")
df = pd.read_csv(data_path)

# 2. Run k-means (k=2) on the engagement & experience scores (Task 4.4)
print("[INFO] Executing K-Means clustering (k=2) on subscriber metrics...")
X_cluster = df[['Engagement_Score', 'Experience_Score']]

# n_init=10 explicitly declared to bypass future-version algorithm warnings
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
df['Satisfaction_Cluster'] = kmeans.fit_predict(X_cluster)

# 3. Aggregate the average satisfaction & experience score per cluster (Task 4.5)
print("\n" + "="*60)
print("TASK 4.5 AGGREGATED SCORE AVERAGES PER CLUSTER")
print("="*60)
cluster_summary = df.groupby('Satisfaction_Cluster')[['Satisfaction_Score', 'Experience_Score', 'Engagement_Score']].mean()
print(cluster_summary)

# 4. Export the final table structure into a local Database (Task 4.6)
db_path = os.path.join(current_dir, "telecom_production.db")
print("\n" + "="*60)
print("TASK 4.6 EXPORTING INFRASTRUCTURE TO RELATIONAL DATABASE")
print("="*60)

# Connect to SQLite
conn = sqlite3.connect(db_path)

# DYNAMIC KEY CHECK: Match whatever User ID column is currently in the dataframe
possible_id_cols = ['MSISDN/Number', 'MSISDN', 'User_ID', 'Bearer Id', 'customer_id']
id_col = None

for col in possible_id_cols:
    if col in df.columns:
        id_col = col
        break

if id_col is None:
    # Fallback to the first column if no known ID name matches
    id_col = df.columns[0]

print(f"[INFO] Using identifier column: '{id_col}' for database primary key lookup.")

# Isolate columns required by project specs [cite: 262]
export_df = df[[id_col, 'Engagement_Score', 'Experience_Score', 'Satisfaction_Score', 'Satisfaction_Cluster']].copy()

# Clean up column names for safe SQL table structure syntax
export_df.columns = ['User_ID', 'Engagement_Score', 'Experience_Score', 'Satisfaction_Score', 'Satisfaction_Cluster']

# Write records to an engineering table named 'user_satisfaction' [cite: 262]
export_df.to_sql('user_satisfaction', conn, if_exists='replace', index=False)
print(f"[SUCCESS] Exported {len(export_df):,} customer records to database table successfully.")

# 5. Run validation SELECT query to print operational verification logs 
print("\n[SQL TEST] Running validation: 'SELECT * FROM user_satisfaction LIMIT 5;'")
query_result = pd.read_sql("SELECT * FROM user_satisfaction LIMIT 5;", conn)
print(query_result)

# Close database connections cleanly
conn.close()
print(f"\n[SUCCESS] Local pipeline backend database updated at:\n -> {db_path}")