from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd
import json
import numpy as np

app = Flask(__name__)
CORS(app)  # Enable CORS for React Native to access

# Load Model and Columns
try:
    model = joblib.load('rent_model.pkl')
    with open('model_columns.json', 'r') as f:
        model_columns = json.load(f)
    print("Model and columns loaded successfully.")
except Exception as e:
    print(f"Error loading model files: {e}")
    print("Please ensure 'rent_model.pkl' and 'model_columns.json' are in the same directory.")

@app.route('/')
def home():
    return "SmartRent AI API is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 1. Get JSON data from app
        data = request.json
        
        # 2. Extract input data
        # We create a dictionary matching the raw inputs
        input_data = {
            'Area': float(data['area']),
            'Room': float(data['room']),
            'Bath': float(data['bath']),
            # We keep categorical data to process into dummy variables
            'Division': data['division'],
            'District': data['district'],
            'Thana': data['thana'],
            'Location': data['location']
        }

        # 3. Create DataFrame
        query_df = pd.DataFrame([input_data])

        # 4. One-Hot Encode
        # We treat this single row exactly like the training data
        query_encoded = pd.get_dummies(query_df, columns=['Division', 'District', 'Thana', 'Location'])

        # 5. Align with Training Columns
        # This is the most critical step. The user input might result in 'Division_Dhaka',
        # but the model expects 'Division_Chittagong' to exist (even if 0).
        # We reindex to match the training columns, filling missing ones with 0.
        query_encoded = query_encoded.reindex(columns=model_columns, fill_value=0)

        # 6. Predict
        prediction = model.predict(query_encoded)

        # 7. Return Result
        return jsonify({
            'status': 'success',
            'predicted_rent': round(prediction[0], 2)
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

if __name__ == '__main__':
    # Run on 0.0.0.0 to be accessible by mobile emulator/device
    app.run(debug=True, host='0.0.0.0', port=5000)