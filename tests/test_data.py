import unittest
import pandas as pd
from src.data import load_data, preprocess_data, split_data
from src.config import DATA_PATH

class TestDataPipeline(unittest.TestCase):
    def test_load_and_preprocess(self):
        df = load_data(DATA_PATH)
        X, y = preprocess_data(df)
        self.assertFalse(X.empty)
        self.assertEqual(len(X), len(y))
        self.assertNotIn('customerID', X.columns)
    def test_split(self):
        df = load_data(DATA_PATH)
        X, y = preprocess_data(df)
        X_train, X_test, y_train, y_test = split_data(X, y)
        self.assertGreater(len(X_train), 0)
        self.assertGreater(len(X_test), 0)
        self.assertEqual(len(X_train) + len(X_test), len(X))

if __name__ == "__main__":
    unittest.main()
