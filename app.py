from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load the trained model
model = joblib.load('model/bengaluru_price_model.pkl')

# Load dataset again to get locations for the dropdown
data = pd.read_csv('data/Bengaluru_House_Data.csv')
data['location'] = data['location'].apply(lambda x: x.strip() if isinstance(x, str) else x)
location_stats = data['location'].value_counts(ascending=False)
locations = sorted(location_stats.index)

@app.route('/')
def home():
    return render_template('index.html', locations=locations)

@app.route('/predict', methods=['POST'])
def predict():
    location = request.form['location']
    sqft = float(request.form['sqft'])
    bath = int(request.form['bath'])
    bhk = int(request.form['bhk'])

    x = pd.DataFrame([[location, sqft, bath, bhk]], 
                     columns=['location', 'total_sqft', 'bath', 'bhk'])
    prediction = model.predict(x)[0]

    return render_template('index.html', 
                           locations=locations,
                           prediction_text=f"🏠 Estimated Price: ₹{prediction:.2f} lakhs")

if __name__ == "__main__":
    app.run(debug=True)