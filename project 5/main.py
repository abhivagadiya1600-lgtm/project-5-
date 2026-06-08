import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("telcom_data (2).xlsx - Sheet1.csv")
df['Start'] = pd.to_datetime(df['Start'])
df['End'] = pd.to_datetime(df['End'])

print("Dataset Shape:", df.shape)

analysis_df = df.drop(columns=['IMSI', 'MSISDN/Number', 'Bearer Id', 'IMEI'])

print("\n" + "="*40 + "\nData Types:\n" + "="*40)
print(analysis_df.dtypes)

print("\n" + "="*40 + "\nMissing Values:\n" + "="*40)
print(analysis_df.isnull().sum())

print("\n" + "="*40 + "\nStatistical Summary:\n" + "="*40)
print(analysis_df.describe().T)

print("\n" + "="*40 + "\nFirst 5 Rows:\n" + "="*40)
pd.set_option('display.max_columns', 10)  # Prevents terminal text wrapping clutter
print(analysis_df.head())

plt.figure(figsize=(10, 5))
sns.histplot(analysis_df['Avg RTT DL (ms)'].dropna(), bins=50, kde=True, color='royalblue')
plt.title('Distribution of Downlink Round Trip Time (Latency)')
plt.xlabel('RTT DL (ms)')
plt.ylabel('Count')
plt.show()

print("\n" + "="*50)
print("TOP 5 LOCATIONS WITH THE SLOWEST DOWNLINK SPEEDS")
print("="*50)

# Group by location and get average throughput, sorting from lowest to highest
slowest_locations = (
    analysis_df.groupby('Last Location Name')['Avg Bearer TP DL (kbps)']
    .mean()
    .sort_values(ascending=True)
    .head(5)
)
print(slowest_locations)

print("\n" + "="*50)
print("CORE NETWORK KPI CORRELATION MATRIX")
print("="*50)

# Select key performance indicators to see how they interact
kpis = [
    'Avg RTT DL (ms)', 
    'Avg Bearer TP DL (kbps)', 
    'TCP DL Retrans. Vol (Bytes)'
]

correlation_matrix = analysis_df[kpis].corr()
print(correlation_matrix)

plt.figure(figsize=(10, 6))
sns.scatterplot(
    data=analysis_df, 
    x='Avg RTT DL (ms)', 
    y='Avg Bearer TP DL (kbps)', 
    alpha=0.4, 
    color='crimson'
)
plt.title('Network Health: Throughput Speed vs. Latency')
plt.xlabel('Downlink Latency / Round Trip Time (ms)')
plt.ylabel('Downlink Throughput Speed (kbps)')
plt.grid(True, linestyle='--', alpha=0.5)

# This prevents closing the script completely if you have multiple plots
plt.show()

print("\n" + "="*50)
print("CREATING NEW FEATURE: Session Duration (Seconds)")
print("="*50)

# Calculate duration in seconds from your datetime objects
analysis_df['Session_Duration_Sec'] = (analysis_df['End'] - analysis_df['Start']).dt.total_seconds()

print(analysis_df[['Start', 'End', 'Session_Duration_Sec']].head())

print("\n" + "="*50)
print("CREATING NEW FEATURE: Total Data Volume (Bytes)")
print("="*50)

# Combine download and upload volumes (Make sure these match your exact column names)
analysis_df['Total_Data_Volume_Bytes'] = analysis_df['Total DL (Bytes)'] + analysis_df['Total UL (Bytes)']

# Convert to Megabytes (MB) for easier interpretation
analysis_df['Total_Data_Volume_MB'] = analysis_df['Total_Data_Volume_Bytes'] / (1024 * 1024)

print(analysis_df[['Total DL (Bytes)', 'Total UL (Bytes)', 'Total_Data_Volume_MB']].head())

print("\n" + "="*50)
print("BINNING LATENCY INTO USER EXPERIENCE CATEGORIES")
print("="*50)

# Define boundaries for latency thresholds (e.g., <50ms is Good, 50-150ms is Fair, >150ms is Poor)
bins = [0, 50, 150, float('inf')]
labels = ['Good', 'Fair', 'Poor']

analysis_df['Network_Experience'] = pd.cut(analysis_df['Avg RTT DL (ms)'], bins=bins, labels=labels)

# See the count of users in each category
print(analysis_df['Network_Experience'].value_counts())
# Save the engineered dataset
output_file = "telecom_cleaned_and_engineered.csv"
analysis_df.to_csv(output_file, index=False)

print(f"\n🚀 Success! Cleaned and engineered dataset saved to: {output_file}")

