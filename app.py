from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load the trained model and scaler
try:
    with open('fetal_health1.pkl', 'rb') as file:
        model = pickle.load(file)
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
    print("Model and scaler loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    scaler = None

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/contact')
def contact():
    return render_template('contact.html')

@app.route('/predict')
def index():
    return render_template('index.html')

@app.route('/predict_result', methods=['POST'])
def predict_result():
    try:
        if model is None or scaler is None:
            return render_template('outputt.html', 
                                 prediction="Error: Model not loaded. Please train the model first.",
                                 result_class="error")
        
        # Get form data - 8 features
        baseline_value = float(request.form['baseline_value'])
        accelerations = float(request.form['accelerations'])
        fetal_movement = float(request.form['fetal_movement'])
        uterine_contractions = float(request.form['uterine_contractions'])
        light_decelerations = float(request.form['light_decelerations'])
        severe_decelerations = float(request.form['severe_decelerations'])
        prolongued_decelerations = float(request.form['prolongued_decelerations'])
        abnormal_short_term_variability = float(request.form['abnormal_short_term_variability'])
        
        # Create feature array
        features = np.array([[
            baseline_value,
            accelerations,
            fetal_movement,
            uterine_contractions,
            light_decelerations,
            severe_decelerations,
            prolongued_decelerations,
            abnormal_short_term_variability
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        
        # Map prediction to class name
        class_names = {1.0: 'Normal', 2.0: 'Suspect', 3.0: 'Pathological'}
        result = class_names.get(prediction, 'Unknown')
        
        # Determine result class for styling
        result_class = 'normal' if prediction == 1.0 else ('suspect' if prediction == 2.0 else 'pathological')
        
        return render_template('outputt.html', prediction=result, result_class=result_class)
    
    except ValueError as e:
        return render_template('outputt.html', 
                             prediction="Error: Please enter valid numeric values for all fields.",
                             result_class="error")
    except Exception as e:
        return render_template('outputt.html', 
                             prediction=f"Error: {str(e)}",
                             result_class="error")

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
