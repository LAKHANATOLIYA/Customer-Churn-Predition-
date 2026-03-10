"""
Data loading, cleaning, and preprocessing utilities for Customer Churn project.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def load_data(path: str) -> pd.DataFrame:
    """Load customer churn data from CSV."""
    return pd.read_csv(path)


def preprocess_data(df: pd.DataFrame):
    """Clean and preprocess the data, return features and target."""
    df = df.copy()
    # Drop customerID
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
    # Convert TotalCharges to numeric
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df = df.dropna()
    # Encode categorical variables
    for col in df.select_dtypes(include=['object']).columns:
        if col != 'Churn':
            df[col] = LabelEncoder().fit_transform(df[col])
    # Encode target
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    return X, y


def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
