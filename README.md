# Explainable Phishing Website Scorer

Machine learning project that estimates how likely a website is to be phishing
from 30 pre-computed webpage characteristics, explains the risky features with
SHAP, and serves the model in a Streamlit app.

## Live app
**Try it online:** https://phishing-scorer-ecu.streamlit.app

Deployed on Streamlit Community Cloud from `app/app.py` (Python 3.13, dependencies in `app/requirements.txt`).

## Dataset
- **Name:** Phishing Websites (UCI Machine Learning Repository, id 327)
- **Citation:** Mohammad, R. & McCluskey, L. (2012). Phishing Websites [Dataset].
  UCI Machine Learning Repository. https://doi.org/10.24432/C51W2X
- **License:** CC BY 4.0
- **Size:** 11,055 websites × 30 features + 1 target (`result`: -1 phishing, 1 legitimate)

## Setup

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```


## Project structure
- `data/raw/` – original dataset (never edited)
- `data/processed/` – cleaned data, plus the fixed train/test split (`train.csv`, `test.csv`)
- `notebooks/` – one notebook per phase (01–07)
- `src/` – shared Python code (feature lists, preprocessing) used by notebooks and the app
- `models/` – saved model
- `app/` – Streamlit app (`app.py`) and three example websites (`examples.json`)
- `reports/` – figures for the report
- `docs/` – team guide and plan

## Run the app locally
From the project folder, with the virtual environment active:
```powershell
venv\Scripts\activate
streamlit run app/app.py
```
Your browser opens at `http://localhost:8501`. Pick an example (or fill the 30 fields across the 4 tabs) and press **Check website**. The app shows:
- the verdict (phishing if the risk score is 40 or more — threshold chosen in Phase 6),
- a phishing risk score from 0 to 100,
- the top reasons behind the score (SHAP), with ⚠ on counter-intuitive reasons.

The app never opens or visits any website; it only uses the values selected in the form. Stop it with **Ctrl+C** in the terminal.
