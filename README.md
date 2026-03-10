# Customer Churn Prediction Project

A professional, production-ready machine learning project to predict customer churn using the Telco Customer Churn dataset.

## Features
- Modular code for data, modeling, and app logic
- Streamlit app for interactive predictions
- Professional EDA and model training notebook
- Unit and integration tests
- Easily extensible and maintainable

## Project Structure
```
Customer_churn/
├── app/
│   └── app.py
├── data/
│   └── Telco-Customer-Churn.csv
├── models/
│   └── churn_model.pkl
├── notebooks/
│   └── CustomerChurn_EDA_Modeling.ipynb
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   └── model.py
├── tests/
│   ├── test_data.py
│   └── test_model.py
├── requirements.txt
├── train.py
└── README.md
```

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Train the model:
   ```bash
   python train.py
   ```
3. Run the Streamlit app:
   ```bash
   streamlit run app/app.py
   ```
4. Run tests:
   ```bash
   python -m unittest discover tests
   ```

## Notes
- Update the Streamlit app and model features as needed for your use case.
- See the notebook for EDA and modeling details.
