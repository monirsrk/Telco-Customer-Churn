# Telecom Customer Churn & Retention Engine
## LIVE DEMO: https://telco-customer-churn-aczpjacgfjzc6tjzgqv8ra.streamlit.app/
## Dataset
IBM Telco Customer Churn dataset from Kaggle:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

Expected raw file: `WA_Fn-UseC_-Telco-Customer-Churn.csv` (or `Telco-Customer-Churn.csv`).

## Run the notebook
Open `Telco_Customer_Churn_Complete_Project.ipynb` in Jupyter or Google Colab.
If using Colab, upload the CSV or allow the notebook's IBM public mirror fallback to load it.
**Replace the placeholder random state with the last four digits of your Student ID.**
Run all cells. The notebook creates `model.pkl` and `feature_columns.pkl`.

## Run the web application
Keep `app.py`, `model.pkl`, and `requirements.txt` in the same directory.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy
Push `app.py`, `model.pkl`, and `requirements.txt` to GitHub, then deploy the repository using Streamlit Community Cloud.

## Important
Do not invent evaluation results. Run the notebook and use its actual metrics in your report. The model is a decision-support tool, not a guarantee of customer churn.
