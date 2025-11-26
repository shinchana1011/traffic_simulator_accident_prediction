import joblib
import pandas as pd
import numpy as np

# Load model
model = joblib.load("model.joblib")

# Example input from simulation
# input_data = {
#     "avgSpeed": 35,
#     "avgHeadway": 1.8,
#     "density": 45,
#     "weather": "rain"
# }

input_data = {
    "avgSpeed": 70,
    "avgHeadway": 0.5,
    "density": 85,
    "weather": "rain"
}


df = pd.DataFrame([input_data])

# Predict probability
prob = model.predict_proba(df)[0][1]   # Probability of accident = 1

# Predict class
prediction = model.predict(df)[0]

print("Accident Probability:", prob)
print("Accident Predicted:", prediction)
