# Disease Prediction: Symptom-Based Healthcare Analytics Web App

[![Lint](https://github.com/Rajdeep-Sutariya/symptom-disease-prediction/actions/workflows/lint.yml/badge.svg)](https://github.com/Rajdeep-Sutariya/symptom-disease-prediction/actions/workflows/lint.yml)

**Question:** Given the symptoms a person reports, which condition is most likely, and which doctors and labs could they contact next?

A Flask web app where users pick up to five symptoms from a list of 132 and get the most likely of 41 conditions, predicted by a Decision Tree classifier. The app also includes doctor and lab directories, user accounts, a feedback form and an admin panel, all backed by a SQL database.

> ⚠️ **Educational project only.** It is not a medical device and must not be used for diagnosis. Always consult a qualified doctor.

## Key results

| Check | Result |
|---|---|
| Provided test set (`Testing.csv`, 41 cases, one per disease) | **41 / 41 correct (100%)** |
| Stricter check: duplicates removed, 33% hold-out | **73.3% accuracy** |
| Effect of the symptom-index bug fix (Dec 2026) | 8 / 41 correct before → 41 / 41 after |

**Reading these numbers honestly:** the training file has 4,920 rows but only **304 unique symptom combinations**, so the same patterns show up in both training and test data. The 100% score mostly reflects that overlap. The 73.3% figure, measured on de-duplicated data, is a better estimate of how the model would do on new patients.

## About the data
- **Training.csv:** 4,920 records, 132 binary symptom columns (1 = present), and the target `prognosis` with 41 conditions (120 records each).
- **Testing.csv:** 41 records, one per condition.
- **DataBases/test.db:** SQLite seed data for the app's directories (127 doctors, 14 laboratories).

## Features
- Symptom → disease prediction (Decision Tree, scikit-learn)
- Doctor and laboratory finder backed by SQL tables
- User registration and login with hashed passwords (passlib)
- Password reset by email (credentials read from environment variables)
- Admin dashboard (Flask-Admin) to manage users, doctors, labs and feedback

## Tech stack
Python · pandas · NumPy · scikit-learn · Flask · Flask-SQLAlchemy · SQLite · Flask-Admin · WTForms · HTML/CSS/JavaScript

## Run it locally
```bash
git clone https://github.com/Rajdeep-Sutariya/symptom-disease-prediction.git
cd symptom-disease-prediction
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
python Disease-Prediction.py
```
Open http://127.0.0.1:5000. Tested with Python 3.13.

**Optional (password-reset emails):** set these before starting the app:
```bash
export EMAIL_ADDRESS="your-address@gmail.com"
export EMAIL_PASSWORD="your-app-password"   # a Gmail App Password, never your real password
```

## Project structure
```
Disease-Prediction.py   Flask app, database models and the prediction model
templates/              HTML pages + Training.csv / Testing.csv
static/                 CSS, JS, images
DataBases/test.db       SQLite seed data (doctors, labs)
```

## Limitations and next steps
- Because of the heavy duplication, evaluate with grouped cross-validation on unique symptom patterns.
- Compare with Naive Bayes and Random Forest, and show a confidence score for the top 3 conditions instead of one answer.
- Split the single 650-line script into modules (`models.py`, `routes.py`, `ml.py`).
- Move the CSV data out of `templates/` into a `data/` folder.
