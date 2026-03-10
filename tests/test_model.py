import unittest
from src.model import train_model, evaluate_model
from src.data import load_data, preprocess_data, split_data
from src.config import DATA_PATH

class TestModel(unittest.TestCase):
    def test_train_and_evaluate(self):
        df = load_data(DATA_PATH)
        X, y = preprocess_data(df)
        X_train, X_test, y_train, y_test = split_data(X, y)
        model = train_model(X_train, y_train)
        acc, report = evaluate_model(model, X_test, y_test)
        self.assertGreater(acc, 0.5)  # Expect at least 50% accuracy

if __name__ == "__main__":
    unittest.main()
