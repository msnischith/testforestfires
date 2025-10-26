import pickle
from flask import Flask, request, render_template
import numpy as np
import pandas as pd

# Initialize app
app = Flask(__name__)

# Load models
ridge_model = pickle.load(open("models/ridge.pkl", "rb"))
scaler_model = pickle.load(open("models/scaler.pkl", "rb"))

# Columns used by your scaler/model
columns = ['Temperature','RH','Ws','Rain','FFMC','DMC','ISI','Classes','Region']

# Home page
@app.route('/')
def index():
    return render_template('index.html')

# Prediction route
@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == "POST":
        # Get numeric inputs
        Temperature = float(request.form.get('Temperature'))
        RH = float(request.form.get('RH'))
        Ws = float(request.form.get('Ws'))
        Rain = float(request.form.get('Rain'))
        FFMC = float(request.form.get('FFMC'))
        DMC = float(request.form.get('DMC'))
        ISI = float(request.form.get('ISI'))

        # Get categorical inputs
        Classes = request.form.get('Classes')
        Region = request.form.get('Region')

        # Encode categorical fields
        class_val = 1 if Classes.lower() == 'fire' else 0
        region_val = 1 if Region.lower() == 'bejaia' else 0

        # Combine into DataFrame
        input_df = pd.DataFrame([[Temperature, RH, Ws, Rain, FFMC, DMC, ISI, class_val, region_val]],
                                columns=columns)

        # Scale and predict
        scaled_data = scaler_model.transform(input_df)
        prediction = ridge_model.predict(scaled_data)[0]

        # Return result to template
        return render_template('home.html', results=round(prediction, 2))
    else:
        return render_template('home.html')

if __name__ == '__main__':
    app.run(debug=True)
