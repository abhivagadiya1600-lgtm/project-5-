import pandas as pd
import numpy as np  # <-- ADD THIS LINE HERE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

# Right under your imports, make sure this variable is explicitly set
current_dir = os.path.dirname(os.path.abspath(__file__))

# 1. Load your cleaned data
df = pd.read_csv("telecom_cleaned_and_engineered.csv")

# 2. Drop rows with missing values in our key target or features
df = df.dropna(subset=['Network_Experience'])

# 3. Define Features (X) and Target (y)
# Selecting numerical columns that impact experience
feature_cols = [
    'Avg Bearer TP DL (kbps)', 
    'TCP DL Retrans. Vol (Bytes)', 
    'Session_Duration_Sec',
    'Total_Data_Volume_MB'
]
X = df[feature_cols]
y = df['Network_Experience']

# 4. Split into Training and Testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"Training set size: {X_train.shape[0]} rows")
print(f"Testing set size: {X_test.shape[0]} rows")

# 5. Feature Scaling (Normalizes variations in magnitudes between Bytes and Megabytes)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Initialize and Train the Random Forest Classifier
print("Training the Random Forest Model... (This may take a brief moment)")
model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=12, n_jobs=-1)
model.fit(X_train_scaled, y_train)

# 7. Evaluate the Model
y_pred = model.predict(X_test_scaled)

print("\n" + "="*60)
print("MACHINE LEARNING CLASSIFICATION REPORT")
print("="*60)
print(classification_report(y_test, y_pred))

# 8. Feature Importance (Find out which metric matters most)
importances = model.feature_importances_
print("="*60)
print("FEATURE IMPORTANCE RANKINGS:")
print("="*60)
for feature, importance in zip(feature_cols, importances):
    print(f"- {feature}: {importance:.4f}")

import seaborn as sns
import matplotlib.pyplot as plt

# 9. Generate and Plot the Confusion Matrix
print("\nGenerating Confusion Matrix Plot...")
cm = confusion_matrix(y_test, y_pred, labels=['Good', 'Fair', 'Poor'])

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm, 
    annot=True, 
    fmt='d', 
    cmap='Blues',
    xticklabels=['Good', 'Fair', 'Poor'],
    yticklabels=['Good', 'Fair', 'Poor']
)
plt.title('Network Experience Confusion Matrix')
plt.xlabel('Predicted Labels')
plt.ylabel('True Labels')
plt.tight_layout()

# Save the plot so it doesn't get lost
plt.savefig("ml_confusion_matrix.png", dpi=300)
plt.show()    

# 10. Interactive Testing Function for Live Network Optimization
def predict_live_session(throughput, retransmissions, duration, volume_mb):
    """
    Takes live session KPIs, scales them correctly, and predicts the user experience.
    """
    # Create a 2D array or DataFrame matching the training layout
    raw_input = np.array([[throughput, retransmissions, duration, volume_mb]])
    
    # Crucial step: Scale the input using the exact same weights used on the training set
    scaled_input = scaler.transform(raw_input)
    
    # Get the prediction string ('Good', 'Fair', or 'Poor')
    prediction = model.predict(scaled_input)[0]
    
    # Get the probability confidence score for the prediction
    probabilities = model.predict_proba(scaled_input)[0]
    classes = model.classes_
    confidence = max(probabilities) * 100
    
    print("\n" + "-"*45)
    print("[SIMULATION] LIVE NETWORK SESSION SIMULATION RESULTS")
    print(f"Predicted Experience State: {prediction.upper()}")
    print("-"*45)
    print(f"Inputs: Speed: {throughput:,} kbps | Drops: {retransmissions:,} Bytes | Dur: {duration}s | Vol: {volume_mb}MB")
    print(f"Predicted Experience State: >>> {prediction.upper()} <<<")
    print(f"Model Confidence Score: {confidence:.2f}%")
    print("-"*45)

# --- SIMULATION TEST RUNS ---

# Test Case 1: High speed, low retransmissions (Should predict 'Good' or 'Fair')
predict_live_session(throughput=150000, retransmissions=500, duration=120, volume_mb=450)

# Test Case 2: Extreme low speed, high drop volume (Should predict 'Poor')
predict_live_session(throughput=4500, retransmissions=850000, duration=600, volume_mb=12)
import joblib

print("\n" + "="*50)
print("EXPORTING PRODUCTION MODEL ARTIFACTS")
print("="*50)

model_filename = os.path.join(current_dir, "network_rf_model.pkl")
scaler_filename = os.path.join(current_dir, "network_scaler.pkl")

joblib.dump(model, model_filename)
joblib.dump(scaler, scaler_filename)

print(f"[SUCCESS] Model successfully serialized and saved to: {model_filename}")
print(f"[SUCCESS] Scaler successfully serialized and saved to: {scaler_filename}")
