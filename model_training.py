import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import joblib

# Load dataset
def load_data():
    df = pd.read_csv('data/data.csv')
    # Drop unnecessary columns
    df = df.drop(['id', 'Unnamed: 32'], axis=1)
    # Convert diagnosis to binary (M = 1, B = 0)
    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})
    return df

# Preprocess data
def preprocess_data(df):
    X = df.drop('diagnosis', axis=1)
    y = df['diagnosis']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler

# Train models
def train_models(X_train, y_train):
    models = {
        'Random Forest': RandomForestClassifier(random_state=42),
        'SVM': SVC(probability=True, random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42)
    }
    
    for name, model in models.items():
        model.fit(X_train, y_train)
    
    return models

# Evaluate models
def evaluate_models(models, X_test, y_test):
    results = []
    
    for name, model in models.items():
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        metrics = {
            'Model': name,
            'Accuracy': accuracy_score(y_test, y_pred),
            'Precision': precision_score(y_test, y_pred),
            'Recall': recall_score(y_test, y_pred),
            'F1 Score': f1_score(y_test, y_pred),
            'ROC AUC': roc_auc_score(y_test, y_prob)
        }
        results.append(metrics)
    
    return pd.DataFrame(results)

# Main function
def main():
    # Load and preprocess data
    df = load_data()
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    # Train models
    models = train_models(X_train, y_train)
    
    # Evaluate models
    evaluation_results = evaluate_models(models, X_test, y_test)
    print(evaluation_results)
    
    # Select best model (based on F1 score)
    best_model_name = evaluation_results.loc[evaluation_results['F1 Score'].idxmax(), 'Model']
    best_model = models[best_model_name]
    
    # Save best model and scaler
    joblib.dump(best_model, 'best_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    
    print(f"\nBest model: {best_model_name}")

if __name__ == "__main__":
    main()