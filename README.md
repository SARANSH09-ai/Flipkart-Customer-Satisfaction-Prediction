# Flipkart Customer Satisfaction (CSAT) Prediction

## Project overview
This project uses historical customer-support survey records to classify whether a support interaction is associated with dissatisfaction.

- Dataset: `data/Customer_support_data.csv`
- Rows and columns: 85,907 records and 20 original columns
- Target: CSAT 1–3 = dissatisfied; CSAT 4–5 = satisfied
- Notebook: `Flipkart_CSAT_Classification.ipynb`
- Optional UI: `app.py`

## Folder structure
```
Flipkart_Customer_Satisfaction_Project/
├── data/
│   └── Customer_support_data.csv
├── artifacts/                    # created after running notebook
├── Flipkart_CSAT_Classification.ipynb
├── app.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
└── PRESENTATION_SCRIPT.md
```

## Run on Windows (VS Code / PowerShell)
1. Install Python 3.10 or newer.
2. Extract the ZIP file.
3. Open the extracted folder in VS Code.
4. Open Terminal → New Terminal.
5. Create a virtual environment:
   `py -m venv .venv`
6. Activate it:
   `.\.venv\Scripts\Activate.ps1`
   If PowerShell blocks activation, use Command Prompt or run:
   `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
   then activate again.
7. Install libraries:
   `python -m pip install -r requirements.txt`
8. Start Jupyter:
   `python -m notebook`
9. Open `Flipkart_CSAT_Classification.ipynb`, select the Python kernel, and choose **Run All**.
10. Confirm that the notebook creates `artifacts/csat_model.joblib`.

## Run the web app
After completing the notebook:
`streamlit run app.py`

## Important notes
- The notebook performs the train/test split before fitting preprocessing.
- It compares a majority-class baseline, Logistic Regression, Random Forest and Extra Trees.
- The best model is selected using test-set PR-AUC. The notebook prints the actual metrics from your run.
- Do not copy old metric values from a previous experiment unless they match this notebook's current output.
- Predictions are estimates and should not be used as the sole basis for decisions.
