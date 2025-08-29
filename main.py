import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

# 1. Generate synthetic transaction data
def generate_transaction_data(n_samples=10000):
    """Generate synthetic transaction data with features that might indicate fraud"""
    data = {
        'amount': np.random.exponential(100, n_samples),
        'time_of_day': np.random.randint(0, 24, n_samples),
        'day_of_week': np.random.randint(0, 7, n_samples),
        'merchant_category': np.random.randint(0, 10, n_samples),
        'customer_history': np.random.normal(0, 1, n_samples),
        'location_mismatch': np.random.choice([0, 1], n_samples, p=[0.9, 0.1]),
        'device_change': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
        'previous_chargebacks': np.random.poisson(0.1, n_samples)
    }

    df = pd.DataFrame(data)

    # Create synthetic fraud indicators based on patterns
    fraud_probability = (
        0.1 * (df['amount'] > 500) + 
        0.2 * (df['location_mismatch'] == 1) +
        0.3 * (df['device_change'] == 1) +
        0.1 * (df['time_of_day'] < 6) +
        0.2 * (df['previous_chargebacks'] > 0) +
        0.1 * (df['merchant_category'] == 9)  # high-risk merchant category
    )

    # Add some noise
    fraud_probability += np.random.normal(0, 0.1, n_samples)

    # Convert to binary fraud label (1 = fraud, 0 = legitimate)
    df['is_fraud'] = (fraud_probability > 0.5).astype(int)

    # Make fraud much less common (realistic scenario)
    fraud_indices = df[df['is_fraud'] == 1].index
    remove_fraud = np.random.choice(fraud_indices, size=int(len(fraud_indices) * 0.7), replace=False)
    df.loc[remove_fraud, 'is_fraud'] = 0

    return df

# 2. Generate and explore the data
print("Generating synthetic transaction data...")
transaction_data = generate_transaction_data(10000)
print(f"Dataset shape: {transaction_data.shape}")
print(f"Fraud rate: {transaction_data['is_fraud'].mean():.4f}")

# 3. Data preprocessing
def preprocess_data(df):
    """Preprocess the transaction data"""
    # Separate features and target
    X = df.drop('is_fraud', axis=1)
    y = df['is_fraud']

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Handle class imbalance with SMOTE
    smote = SMOTE(random_state=42)
    X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)

    return X_train_res, X_test_scaled, y_train_res, y_test, scaler

print("Preprocessing data...")
X_train, X_test, y_train, y_test, scaler = preprocess_data(transaction_data)

# 4. Train a Random Forest model
print("Training Random Forest model...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    min_samples_split=5,
    class_weight='balanced',
    random_state=42
)
rf_model.fit(X_train, y_train)

# 5. Evaluate the model
def evaluate_model(model, X_test, y_test, model_name="Model"):
    """Evaluate the model performance"""
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    print(f"\n{model_name} Performance:")
    print("=" * 50)
    print(classification_report(y_test, y_pred))

    # Calculate and display AUC score
    auc_score = roc_auc_score(y_test, y_pred_proba)
    print(f"AUC Score: {auc_score:.4f}")

    # Plot confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()

    return auc_score

# Evaluate Random Forest
rf_auc = evaluate_model(rf_model, X_test, y_test, "Random Forest")

# 6. Train an Isolation Forest model for anomaly detection
print("Training Isolation Forest model...")
iso_forest = IsolationForest(
    n_estimators=100,
    contamination=0.03,  # Expected proportion of anomalies
    random_state=42
)
iso_forest.fit(X_train)

# For Isolation Forest, we need to convert predictions to 0/1 (1 is normal, -1 is anomaly)
iso_predictions = iso_forest.predict(X_test)
# Convert to same format as our labels (-1 -> 1 (fraud), 1 -> 0 (normal))
iso_predictions_binary = np.where(iso_predictions == -1, 1, 0)

# Evaluate Isolation Forest
print("\nIsolation Forest Performance:")
print("=" * 50)
print(classification_report(y_test, iso_predictions_binary))

# 7. Feature importance analysis
feature_names = transaction_data.drop('is_fraud', axis=1).columns
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.title("Feature Importances - Random Forest")
plt.bar(range(len(importances)), importances[indices])
plt.xticks(range(len(importances)), [feature_names[i] for i in indices], rotation=45)
plt.tight_layout()
plt.show()

# 8. Create a function to flag suspicious transactions in real-time
def flag_suspicious_transaction(model, scaler, transaction_features):
    """
    Flag a transaction as suspicious or legitimate

    Parameters:
    model: trained ML model
    scaler: fitted StandardScaler
    transaction_features: dictionary of transaction features

    Returns:
    tuple: (is_suspicious, probability)
    """
    # Convert to DataFrame and scale
    transaction_df = pd.DataFrame([transaction_features])
    transaction_scaled = scaler.transform(transaction_df)

    # Predict
    probability = model.predict_proba(transaction_scaled)[0][1]
    is_suspicious = probability > 0.5  # Using 0.5 as threshold

    return is_suspicious, probability

# 9. Example usage with a new transaction
print("\nExample transaction evaluation:")
# Create a suspicious transaction example
suspicious_transaction = {
    'amount': 750,
    'time_of_day': 3,  # Very early morning
    'day_of_week': 6,  # Weekend
    'merchant_category': 9,  # High-risk category
    'customer_history': -1.5,  # Unusual behavior
    'location_mismatch': 1,  # Location mismatch
    'device_change': 1,  # New device
    'previous_chargebacks': 2  # Previous chargebacks
}

is_suspicious, probability = flag_suspicious_transaction(rf_model, scaler, suspicious_transaction)
print(f"Transaction details: {suspicious_transaction}")
print(f"Suspicious: {is_suspicious}, Probability: {probability:.4f}")

# Create a legitimate transaction example
legitimate_transaction = {
    'amount': 45,
    'time_of_day': 14,  # Afternoon
    'day_of_week': 2,   # Weekday
    'merchant_category': 3,  # Common category
    'customer_history': 0.2,  # Normal behavior
    'location_mismatch': 0,  # No location mismatch
    'device_change': 0,  # Same device
    'previous_chargebacks': 0  # No chargebacks
}

is_suspicious, probability = flag_suspicious_transaction(rf_model, scaler, legitimate_transaction)
print(f"\nTransaction details: {legitimate_transaction}")
print(f"Suspicious: {is_suspicious}, Probability: {probability:.4f}")

# 10. Summary
print("\n" + "="*60)
print("AI SUSPICIOUS TRANSACTION DETECTION SYSTEM SUMMARY")
print("="*60)
print(f"Fraud detection rate: {rf_auc:.4f} AUC")
print("Key features for detection:")
for i, idx in enumerate(indices[:3]):  # Top 3 features
    print(f"  {i+1}. {feature_names[idx]} (importance: {importances[idx]:.4f})")
print("\nThe system is ready to flag suspicious transactions in real-time.")