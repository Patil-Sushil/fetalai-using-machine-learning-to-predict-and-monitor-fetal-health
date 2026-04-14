"""
Quick training script to generate the model files
Run this before starting the Flask app
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
import pickle
import warnings
warnings.filterwarnings('ignore')

print("=" * 50)
print("FetalAI - Model Training")
print("=" * 50)

# Load dataset
print("\n1. Loading dataset...")
df = pd.read_csv('fetal_health.csv')
print(f"   Dataset loaded: {df.shape[0]} samples, {df.shape[1]} features")

# Select 8 features
selected_features = [
    'baseline_value',
    'accelerations',
    'fetal_movement',
    'uterine_contractions',
    'light_decelerations',
    'severe_decelerations',
    'prolongued_decelerations',
    'abnormal_short_term_variability'
]

X = df[selected_features]
y = df['fetal_health']

# Split data
print("\n2. Splitting data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"   Training: {X_train.shape[0]} samples")
print(f"   Testing: {X_test.shape[0]} samples")

# Apply SMOTE
print("\n3. Applying SMOTE for class balancing...")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
print(f"   Balanced training set: {X_train_balanced.shape[0]} samples")

# Scale features
print("\n4. Scaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

# Train Random Forest
print("\n5. Training Random Forest model...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train_balanced)

# Evaluate
from sklearn.metrics import accuracy_score
rf_pred = rf_model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, rf_pred)
print(f"   Model accuracy: {accuracy:.4f}")

# Save model and scaler
print("\n6. Saving model files...")
with open('fetal_health1.pkl', 'wb') as file:
    pickle.dump(rf_model, file)
print("   ✓ Model saved: fetal_health1.pkl")

with open('scaler.pkl', 'wb') as file:
    pickle.dump(scaler, file)
print("   ✓ Scaler saved: scaler.pkl")

print("\n" + "=" * 50)
print("Training completed successfully!")
print("You can now run the Flask app: python app.py")
print("=" * 50)
