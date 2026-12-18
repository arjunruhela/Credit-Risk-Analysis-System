# Credit Risk Analysis System

A Streamlit application for credit-risk analysis, prediction, model comparison, and applicant history.

## Project structure

```text
Credit-Risk-Analysis-Clean/
├── app.py
├── pages/
├── src/                 # training, preprocessing, prediction, database
├── models/              # saved model artifacts and metadata
├── data/raw/            # sample dataset
├── data/processed/
├── tests/
├── generate_data.py
├── requirements.txt
└── .env.example
```

## Run on Windows (PowerShell)

1. Open this folder in VS Code and open a terminal in this folder.
2. Create and activate a virtual environment:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. Start the dashboard:
   ```powershell
   streamlit run app.py
   ```

The supplied trained model artifacts and sample CSV are included. If you want to regenerate the dataset, run `python generate_data.py`. To retrain models, run `python -m src.train` from this folder.

## Notes

- Do not commit a real `.env` file or credentials. `.env.example` is a template.
- Predictions are decision-support estimates, not the sole basis for lending decisions.
- The project has been reorganized from the supplied ZIPs. Run it in your local Python environment to confirm dependency compatibility and application behavior.
