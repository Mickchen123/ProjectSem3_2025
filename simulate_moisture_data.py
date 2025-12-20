import pandas as pd
import numpy as np
from datetime import datetime, timedelta

start_time = datetime(2025, 1, 1, 9, 0, 0)
total_hours = 48
interval_minutes = 30
initial_moisture = 75.0
min_moisture = 30.0
noise_amplitude = 1.5

timestamps = [start_time + timedelta(minutes=i*interval_minutes) for i in range((total_hours*60)//interval_minutes)]
trend = np.linspace(initial_moisture, min_moisture, len(timestamps))
np.random.seed(42)
noise = np.random.normal(0, noise_amplitude, len(timestamps))
moisture_values = trend + noise
moisture_values = np.clip(moisture_values, 0, 100)
moisture_values = np.round(moisture_values, 2)

df = pd.DataFrame({
    "timestamp": [t.strftime("%Y-%m-%d %H:%M:%S") for t in timestamps],
    "moisture(%)": moisture_values
})

df.to_csv("soil_moisture_data.csv", index=False)
print(f"Finished Generating Simulation Moisture Data! Generated{len(df)}data.")
print("Preview:")
print(df.head())