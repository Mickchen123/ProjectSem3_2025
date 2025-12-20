import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("soil_moisture_data.csv")
df["timestamp"] = pd.to_datetime(df["timestamp"])
df.set_index("timestamp", inplace=True)

df["moisture_denoised"] = df["moisture(%)"].rolling(window=3, center=True).mean()
df = df.dropna()

scaler = MinMaxScaler(feature_range=(0, 1))
df["moisture_normalized"] = scaler.fit_transform(df[["moisture_denoised"]])

stats = df[["moisture(%)", "moisture_denoised"]].describe()
print("Results：")
print(stats)

plt.rcParams["figure.figsize"] = (12, 6)
plt.plot(df.index, df["moisture(%)"], label="Raw Data", alpha=0.5)
plt.plot(df.index, df["moisture_denoised"], label="Denoised Data", color="orange", linewidth=2)
plt.title("Soil Moisture Trend Over 2 Days")
plt.xlabel("Time")
plt.ylabel("Moisture (%)")
plt.legend()
plt.grid(True)
plt.savefig("moisture_trend.png", dpi=300, bbox_inches="tight")
plt.show()

df[["moisture_normalized"]].to_csv("preprocessed_data.csv")
print("Finished preprocessing! Saved as preprocessed_data.csv")