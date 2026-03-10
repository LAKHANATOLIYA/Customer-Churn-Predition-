"""
Configuration for file paths and constants.
"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'Telco-Customer-Churn.csv')
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'churn_model.pkl')
