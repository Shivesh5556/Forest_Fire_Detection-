import pickle
from flask import Flask, jsonify, request, render_template
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Initialize Flask app
app = Flask(__name__)

# Load models
regg_model = pickle.load(open('Model/regg_forest1.pkl', 'rb'))
scaler_model = pickle.load(open('Model/scaler_forest1.pkl', 'rb'))

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == "POST":
        try:
            # Collect input values from form
            Temperature = float(request.form.get('Temperature'))
            RH = float(request.form.get('RH'))
            Ws = float(request.form.get('Ws'))
            Rain = float(request.form.get('Rain'))
            FFMC = float(request.form.get('FFMC'))
            DMC = float(request.form.get('DMC'))
            ISI = float(request.form.get('ISI'))
            Classes = float(request.form.get('Classes'))
            Region = float(request.form.get('Region'))

            # Prepare input array
            input_data = np.array([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, Classes, Region]])
            
            # Scale the data
            scaled_data = scaler_model.transform(input_data)

            # Predict using the model
            result = regg_model.predict(scaled_data)

            return render_template("home.html", result=result [0])

        except Exception as e:
            return jsonify({"error": str(e)})
    
    else:
        return render_template('home.html')

if __name__ == '__main__':
    app.run(host="0.0.0.0", debug=True)
