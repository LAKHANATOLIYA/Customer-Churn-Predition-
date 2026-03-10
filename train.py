"""
Script to train and save the churn prediction model.
"""
from src.data import load_data, preprocess_data, split_data
from src.model import train_model, evaluate_model, save_model
from src.config import DATA_PATH, MODEL_PATH


def main():
    df = load_data(DATA_PATH)
    X, y = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_model(X_train, y_train)
    acc, report = evaluate_model(model, X_test, y_test)
    print(f"Test Accuracy: {acc:.4f}")
    print("Classification Report:\n", report)
    save_model(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
