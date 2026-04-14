# FetalAI Project Documentation

## 1. Project Overview

FetalAI is a Flask-based web application that predicts fetal health status using a machine learning model.

The app accepts 8 clinical input features and predicts one of the following classes:

- Normal
- Suspect
- Pathological

This project includes:

- A training pipeline for generating model artifacts
- A Flask web interface for prediction
- HTML templates for Home, About, Contact, and Predict pages

## 2. Tech Stack

- Python 3.x
- Flask
- NumPy
- Pandas
- Scikit-learn
- Imbalanced-learn (SMOTE)
- Matplotlib
- Seaborn

## 3. Folder Structure

- app.py: Flask application entry point
- train_model.py: ML model training script
- fetal_health.csv: Dataset used for training
- fetal_health1.pkl: Trained RandomForest model file
- scaler.pkl: Trained StandardScaler file
- requirements.txt: Python dependencies
- templates/: HTML pages used by Flask

## 4. How Prediction Works

1. User opens the Predict page and enters 8 feature values.
2. Flask receives input at the predict endpoint.
3. Input is converted to numeric format and arranged as feature array.
4. Features are transformed by scaler.pkl.
5. fetal_health1.pkl generates prediction output.
6. Output is mapped to class label and shown on the result page.

## 5. Input Features (8)

1. baseline_value
2. accelerations
3. fetal_movement
4. uterine_contractions
5. light_decelerations
6. severe_decelerations
7. prolongued_decelerations
8. abnormal_short_term_variability

## 6. Setup Instructions

### 6.1 Prerequisites

- Python installed (recommended: Anaconda or Python 3.10+)
- pip available

### 6.2 Install dependencies

From project folder:

pip install -r requirements.txt

## 7. Train the Model

Run this before first app start or whenever retraining is needed:

python train_model.py

Expected artifacts after training:

- fetal_health1.pkl
- scaler.pkl

## 8. Run the Application

Start Flask app:

python app.py

Open in browser:

- http://127.0.0.1:5000

## 9. Flask Routes

- / : Home page
- /about : About page
- /contact : Contact page
- /predict : Prediction form page
- /predict_result (POST) : Handles prediction request

## 10. Model Training Pipeline

The training script performs:

1. Data loading from fetal_health.csv
2. Feature selection (8 selected features)
3. Train/test split with stratification
4. Class balancing using SMOTE
5. Standard scaling with StandardScaler
6. RandomForestClassifier training
7. Accuracy evaluation
8. Saving model and scaler with pickle

## 11. Known Notes

- If model/scaler files are trained with a different scikit-learn version, warning messages can appear.
- Fix by retraining model using current environment:

python train_model.py

## 12. Troubleshooting

### Problem: ModuleNotFoundError

Solution:

- Install dependencies with requirements file.

### Problem: App cannot open app.py from parent folder

Solution:

- Run command from fetalai folder.

### Problem: Model not loaded

Solution:

- Ensure fetal_health1.pkl and scaler.pkl exist.
- Retrain using train_model.py.

### Problem: Invalid form input

Solution:

- Enter valid numeric values in all fields.

## 13. Security and Usage Disclaimer

This system is for educational and research purposes only.
It does not replace medical diagnosis or professional healthcare consultation.

## 14. Future Improvements

- Add input validation on frontend and backend
- Add API endpoint for programmatic prediction
- Save prediction logs for audit and analysis
- Add model version tracking
- Add deployment setup (Docker/Cloud)

## 15. Quick Command Reference

- Install dependencies:
  pip install -r requirements.txt
- Train model:
  python train_model.py
- Run app:
  python app.py
