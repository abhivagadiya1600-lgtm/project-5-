import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Setup absolute directory pathing
current_dir = os.path.dirname(os.path.abspath(__file__))
data_path = os.path.join(current_dir, "telecom_cleaned_and_engineered.csv")

print("[INFO] Loading dataset for Task 4 Satisfaction Analysis...")
df = pd.read_csv(data_path)

# 2. Handle missing data (NaNs) to prevent sklearn execution crashes
# This replaces any blank records with the column's median value
target_cols = ['Total_Data_Volume_MB', 'Avg Bearer TP DL (kbps)', 'Session_Duration_Sec']
for col in target_cols:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

print("[INFO] Data preprocessing complete. Calculating metrics...")

# 3. Normalize engagement and experience metrics (Task 4.1)
scaler = MinMaxScaler()
df['Engagement_Feature'] = scaler.fit_transform(df[['Total_Data_Volume_MB']])
df['Experience_Feature'] = scaler.fit_transform(df[['Avg Bearer TP DL (kbps)']])

# Assign normalized scores (representing anchor behaviors)
df['Engagement_Score'] = df['Engagement_Feature']
df['Experience_Score'] = df['Experience_Feature']

# 4. Compute overall Satisfaction Score as the average of both (Task 4.2)
df['Satisfaction_Score'] = (df['Engagement_Score'] + df['Experience_Score']) / 2

# Print out the top 10 most satisfied customers to the terminal window
print("\n" + "="*60)
print("TOP 10 MOST SATISFIED CUSTOMERS (Task 4.2)")
print("="*60)
top_satisfied = df.sort_values(by='Satisfaction_Score', ascending=False).head(10)
print(top_satisfied[['Avg Bearer TP DL (kbps)', 'Total_Data_Volume_MB', 'Satisfaction_Score']])

# 5. Build and train the Regression Model to predict satisfaction dynamically (Task 4.3)
X = df[['Avg Bearer TP DL (kbps)', 'Total_Data_Volume_MB', 'Session_Duration_Sec']]
y = df['Satisfaction_Score']

# Split into 80% training and 20% validation splits
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression model
reg_model = LinearRegression()
reg_model.fit(X_train, y_train)
y_pred = reg_model.predict(X_test)

# Display model diagnostics error-free
print("\n" + "="*60)
print("TASK 4.3 REGRESSION MODEL EVALUATION PERFORMANCE")
print("="*60)
print(f"Satisfaction Model R2 Score: {r2_score(y_test, y_pred):.4f}")
print(f"Mean Squared Error: {mean_squared_error(y_test, y_pred):.6f}")

# 6. Export data update back into your local workspace
output_path = os.path.join(current_dir, "telecom_satisfaction_results.csv")
df.to_csv(output_path, index=False)
print(f"\n[SUCCESS] Final satisfaction report successfully exported to:\n -> {output_path}")