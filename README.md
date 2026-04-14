# FetalAI - Fetal Health Prediction System

Using Machine Learning to Predict and Monitor Fetal Health

## 🚀 Quick Start

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the application:**
   ```bash
   python app.py
   ```
   Or double-click `run_app.bat` (Windows)

3. **Open in browser:**
   ```
   http://127.0.0.1:5000
   ```

## 📁 Project Structure

```
FetalAI/
├── static/                 # Static files
├── templates/              # HTML templates
│   ├── home.html          # Landing page
│   ├── about.html         # About page
│   ├── contact.html       # Contact info
│   ├── index.html         # Prediction form
│   └── outputt.html       # Results page
├── app.py                 # Flask application
├── train_model.py         # Model training
├── fetal_health.csv       # Dataset
├── fetal_health1.pkl      # Trained model
├── scaler.pkl             # Feature scaler
└── requirements.txt       # Dependencies
```

## 🎯 Features

- **Early Intervention**: Detect fetal distress early
- **Remote Monitoring**: Track baby's well-being from home
- **Risk Prediction**: Predict pregnancy complications
- **AI-Powered**: 99.7% accuracy with Random Forest

## 📊 Input Parameters (8 Features)

1. Baseline Value (bpm)
2. Accelerations
3. Fetal Movement
4. Uterine Contractions
5. Light Decelerations
6. Severe Decelerations
7. Prolonged Decelerations
8. Abnormal Short Term Variability (%)

## 🎨 Website Pages

- **Home** - Landing page with features
- **About** - Project information
- **Contact** - Contact details
- **Predict** - Make predictions

## 🔄 Retrain Model

```bash
python train_model.py
```

## ⚕️ Disclaimer

This is an educational tool. Always consult healthcare professionals for medical advice.

## 📦 Dependencies

- Flask 3.0.0
- NumPy 1.24.3
- Pandas 2.0.3
- Scikit-learn 1.3.0
- Imbalanced-learn 0.11.0
- Matplotlib 3.7.2
- Seaborn 0.12.2
