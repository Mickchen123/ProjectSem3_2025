import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

df = pd.read_csv("preprocessed_data.csv", index_col="timestamp")
data = df["moisture_normalized"].values.reshape(-1, 1)
seq_len = 16
pred_steps = 24

def create_sequences(data, seq_len, pred_steps):
    X, y = [], []
    for i in range(len(data) - seq_len - pred_steps + 1):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len:i+seq_len+pred_steps])
    return np.array(X), np.array(y)

X, y = create_sequences(data, seq_len, pred_steps)
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)
y_train_flat = y_train.reshape(y_train.shape[0], -1)
y_test_flat = y_test.reshape(y_test.shape[0], -1)

lr_model = LinearRegression()
lr_model.fit(X_train_flat, y_train_flat)
y_lr_pred = lr_model.predict(X_test_flat)
lr_mse = mean_squared_error(y_test_flat, y_lr_pred)
lr_r2 = r2_score(y_test_flat, y_lr_pred)
print(f"Linear Regression - MSE: {lr_mse:.4f}, R²: {lr_r2:.4f}")

device = torch.device("cuda" if torch.cuda.is_available() else "gpu")
X_train_tensor = torch.tensor(X_train, dtype=torch.float32).to(device)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).to(device)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).to(device)

train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)

class LSTM_Moisture_Predictor(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, output_dim=pred_steps, num_layers=2):
        super(LSTM_Moisture_Predictor, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = self.fc(lstm_out[:, -1, :])
        return out

model = LSTM_Moisture_Predictor().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 50
model.train()
for epoch in range(epochs):
    total_loss = 0.0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y.squeeze())
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {total_loss/len(train_loader):.4f}")

model.eval()
with torch.no_grad():
    y_lstm_pred = model(X_test_tensor).cpu().numpy()
    y_test_np = y_test_tensor.cpu().numpy().squeeze()

lstm_mse = mean_squared_error(y_test_np, y_lstm_pred)
lstm_r2 = r2_score(y_test_np, y_lstm_pred)
print(f"LSTM Model - MSE: {lstm_mse:.4f}, R²: {lstm_r2:.4f}")

scaler = MinMaxScaler(feature_range=(0, 1))
raw_data = pd.read_csv("soil_moisture_data.csv")["moisture(%)"].values.reshape(-1, 1)
scaler.fit(raw_data)

y_test_actual = scaler.inverse_transform(y_test_np.reshape(-1, 1)).squeeze()
y_lr_pred_actual = scaler.inverse_transform(y_lr_pred.reshape(-1, 1)).squeeze()
y_lstm_pred_actual = scaler.inverse_transform(y_lstm_pred.reshape(-1, 1)).squeeze()

plt.rcParams["figure.figsize"] = (12, 6)
plt.plot(y_test_actual, label="True Moisture", color="blue", linewidth=2)
plt.plot(y_lr_pred_actual, label="Linear Regression Prediction", color="red", alpha=0.7)
plt.plot(y_lstm_pred_actual, label="LSTM Prediction", color="green", alpha=0.7)
plt.title("Moisture Prediction: True vs Predicted")
plt.xlabel("Test Sample Index")
plt.ylabel("Moisture (%)")
plt.legend()
plt.grid(True)
plt.savefig("prediction_comparison.png", dpi=300, bbox_inches="tight")
plt.show()

torch.save(model.state_dict(), "lstm_moisture_predictor.pth")
print("LSTM model saved to lstm_moisture_predictor.pth")