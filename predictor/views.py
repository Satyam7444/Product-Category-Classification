import os
import joblib
import numpy as np
from django.shortcuts import render
from django.conf import settings

# -----------------------------------
# Model Paths (Corrected)
# -----------------------------------

MODEL_PATH = os.path.join(settings.BASE_DIR, 'predictor', 'model', 'svm_model.pkl')
SCALER_PATH = os.path.join(settings.BASE_DIR, 'predictor', 'model', 'scaler.pkl')
ENCODER_PATH = os.path.join(settings.BASE_DIR, 'predictor', 'model', 'label_encoder.pkl')

# Load Files
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
encoder = joblib.load(ENCODER_PATH)


# -----------------------------------
# Prediction View
# -----------------------------------

def index(request):

    prediction = None

    if request.method == 'POST':

        quantity = float(request.POST['quantity'])
        unit_price = float(request.POST['unit_price'])
        revenue = float(request.POST['revenue'])
        profit = float(request.POST['profit'])
        order_month = float(request.POST['order_month'])
        cost_price = float(request.POST['cost_price'])

        # Same feature order as training
        features = np.array([[

            quantity,
            unit_price,
            revenue,
            profit,
            order_month,
            cost_price

        ]])

        # Scale
        features_scaled = scaler.transform(features)

        # Predict numeric
        pred_numeric = model.predict(features_scaled)

        # Convert → Category name
        pred_label = encoder.inverse_transform(pred_numeric)

        prediction = pred_label[0]

    return render(request, 'index.html', {'prediction': prediction})
