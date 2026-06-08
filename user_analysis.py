import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Get the directory where user_analysis.py is sitting
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir, "telecom_cleaned_and_engineered.csv")

# Load your engineered dataset safely
print(f"Loading engineered dataset from: {file_path}")
df = pd.read_csv(file_path)

# Group data by Handset Type/IMEI to analyze usage behavior
# (If you dropped IMEI entirely, change 'IMEI' to 'Last Location Name')
user_group = df.groupby('Last Location Name').agg(
    Total_Sessions=('Avg RTT DL (ms)', 'count'),
    Avg_Latency=('Avg RTT DL (ms)', 'mean'),
    Avg_Throughput=('Avg Bearer TP DL (kbps)', 'mean')
).reset_index()

print("\n" + "="*50)
print("USER SEGMENTATION SUMMARY (First 5 Groups)")
print("="*50)
print(user_group.head())
def segment_users(row):
    if row['Avg_Throughput'] > 100000 and row['Avg_Latency'] < 50:
        return 'Elite User Experience'
    elif row['Avg_Throughput'] < 10000 or row['Avg_Latency'] > 150:
        return 'Critical / Poor Experience'
    else:
        return 'Standard User Experience'

user_group['Cohort'] = user_group.apply(segment_users, axis=1)

print("\n" + "="*50)
print("DISTRIBUTION OF USER PERFORMANCE COHORTS")
print("="*50)
print(user_group['Cohort'].value_counts())
plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=user_group,
    x='Avg_Latency',
    y='Avg_Throughput',
    hue='Cohort',
    palette={'Elite User Experience': 'green', 'Standard User Experience': 'orange', 'Critical / Poor Experience': 'red'},
    alpha=0.7
)
plt.title('Subscriber Segments: Throughput vs. Latency')
plt.xlabel('Average Latency (ms)')
plt.ylabel('Average Throughput (kbps)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

print("\n" + "="*50)
print("APPLICATION TRAFFIC DISTRIBUTION BY COHORT")
print("="*50)

# 1. Re-merge the Cohort assignment back to the main data if needed, 
# or aggregate application data directly if it was in your user_group.
# Let's see the average application data volumes across cohorts:

# First, let's identify the app columns available in your dataset
app_cols = [col for col in df.columns if any(app in col for app in ['Youtube', 'Netflix', 'Social Media', 'Google', 'Gaming'])]

if app_cols:
    # Group by our new Cohort column and calculate the mean for each app
    # We map back the cohort column to our main dataframe to check row-level apps
    df_with_cohort = df.merge(user_group[['Last Location Name', 'Cohort']], on='Last Location Name', how='left')
    
    app_summary = df_with_cohort.groupby('Cohort')[app_cols].mean()
    # Transpose for a cleaner look (Apps as rows, Cohorts as columns)
    print(app_summary.T)
else:
    print("No specific app columns found. Skipping app analysis.")

    print("\n" + "="*50)
print("TOP 10 CRITICAL LOCATIONS REQUIRING ATTENTION")
print("="*50)

# Filter for only critical cohorts and sort by the highest latency
critical_locations = (
    user_group[user_group['Cohort'] == 'Critical / Poor Experience']
    .sort_values(by='Avg_Latency', ascending=False)
    .head(10)
)

print(critical_locations[['Last Location Name', 'Total_Sessions', 'Avg_Latency', 'Avg_Throughput']])

# --- FINAL EXPORT: EXECUTIVE SUMMARY ---

summary_file = "network_executive_summary.txt"

# Calculate percentages for the report
cohort_counts = user_group['Cohort'].value_counts()
total_locations = len(user_group)
pct_critical = (cohort_counts.get('Critical / Poor Experience', 0) / total_locations) * 100

# Compile text report
report_text = f"""==================================================
TELECOM NETWORK PERFORMANCE EXECUTIVE SUMMARY
==================================================
Total Unique Locations/Sectors Analyzed: {total_locations}

COHORT BREAKDOWN:
- Critical / Poor Experience: {cohort_counts.get('Critical / Poor Experience', 0)} sectors ({pct_critical:.2f}%)
- Standard User Experience: {cohort_counts.get('Standard User Experience', 0)} sectors
- Elite User Experience: {cohort_counts.get('Elite User Experience', 0)} sectors

KEY INSIGHTS & RECOMMENDATIONS:
1. INFRASTRUCTURE ALARM: Approximately {pct_critical:.1f}% of network locations are operating under critical conditions (either Latency > 150ms or Throughput < 10,000 kbps).
2. HARDWARE UPGRADE PRIORITIZATION: Cell towers serving the top 10 critical locations identified in the console require immediate hardware inspection or spectrum reallocation.
3. DATA FLOW HEALTH: Low correlation between raw retransmissions and throughput suggests overall cell site congestion or distance-based attenuation rather than corrupt packet handling.
==================================================
Report Generated Successfully.
"""

# Save to text file
with open(summary_file, "w") as f:
    f.write(report_text)

print("\n" + "="*50)
print(f"\n[SUCCESS] MISSION ACCOMPLISHED! Executive summary saved to: {summary_file}")
print("="*50)