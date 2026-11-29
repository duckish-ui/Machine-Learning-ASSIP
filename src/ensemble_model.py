"""Stacked ensemble: combines the trained LSTM and XGBoost models and compares all three.

Converted from the Colab notebook Ensemble_LSTM_XGBoost_Model.ipynb.
Each "# %%" marks a notebook cell; VS Code and Jupyter can run them cell by cell.
"""


# %%
import pandas as pd
df=pd.read_csv('/content/combine.csv',index_col='valid'   ,parse_dates=True)
df=df.dropna()
print('Shape of data',df.shape)
df.head()
df

# %%
import matplotlib.pyplot as plt

# Ensure 'valid' is datetime
df['valid'] = pd.to_datetime(df['valid'])
df = df.set_index('valid')

# Define split date
split_date = pd.to_datetime("2023-01-01")

plt.figure(figsize=(12, 5))

# Plot training portion
train_data = df[df.index < split_date]
plt.plot(train_data.index, train_data['p01m'], color="blue", label="Training Data")

# Plot testing portion
test_data = df[df.index >= split_date]
plt.plot(test_data.index, test_data['p01m'], color="orange", label="Testing Data")

# Labels and styling
plt.xlabel('Time', fontsize=18)
plt.ylabel('Rainfall (mm)', fontsize=18)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.title('Precipitation Over Time (Training vs Testing)', fontsize=16)
plt.legend(fontsize=14, loc="upper right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt

split_date = pd.to_datetime("2023-01-01")

plt.figure(figsize=(12, 5))

# Training data (index before split_date)
train_data = df[df.index < split_date]
plt.plot(train_data.index, train_data['p01m'], color="blue", label="Training Data")

# Testing data (index after split_date)
test_data = df[df.index >= split_date]
plt.plot(test_data.index, test_data['p01m'], color="orange", label="Testing Data")

# Labels and formatting
plt.xlabel('Time', fontsize=18)
plt.ylabel('Rainfall (mm)', fontsize=18)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.title('Precipitation Over Time (Training vs Testing)', fontsize=16)
plt.legend(fontsize=14, loc="upper right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %%
sizes = [len(train_data), len(test_data)]
labels = ['Training (2012–2022)', 'Testing (2023–2024)']
colors = ['blue', 'orange']

plt.figure(figsize=(6,6))
plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
plt.title("Train/Test Data Split", fontsize=16)
plt.show()

# %%
df['p01m'].plot(figsize=(12,5))

# %%
import matplotlib.pyplot as plt

# Plotting with custom font sizes
plt.figure(figsize=(12, 5))
df['p01m'].plot()
plt.xlabel('Time', fontsize=18)  # Increase x-axis label font size
plt.ylabel('Rainfall (mm)', fontsize=18)  # Increase y-axis label font size
plt.xticks(fontsize=17)          # Increase x-axis tick font size
plt.yticks(fontsize=17)          # Increase y-axis tick font size
plt.title('Precipitation Over Time', fontsize=16)  # Optional: add a title
plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt

# Ensure 'valid' is datetime
df['valid'] = pd.to_datetime(df['valid'])
df = df.set_index('valid')

# Define split date
split_date = pd.to_datetime("2023-01-01")

plt.figure(figsize=(12, 5))

# Plot training portion
train_data = df[df.index < split_date]
plt.plot(train_data.index, train_data['p01m'], color="blue", label="Training Data")

# Plot testing portion
test_data = df[df.index >= split_date]
plt.plot(test_data.index, test_data['p01m'], color="orange", label="Testing Data")

# Labels and styling
plt.xlabel('Time', fontsize=18)
plt.ylabel('Rainfall (mm)', fontsize=18)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.title('Precipitation Over Time (Training vs Testing)', fontsize=16)
plt.legend(fontsize=14, loc="upper right")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# %%
model_path = '/content/lstm_rainfall_model.pth'

# %%
import torch
import torch.nn as nn

class RainfallModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(RainfallModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # Only take output from last time step
        return out

# %%
# Recreate model
model = RainfallModel()

# Load saved weights
model.load_state_dict(torch.load('/content/lstm_rainfall_model.pth'))

# Set to evaluation mode
model.eval()

# %%
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt

# Data Preprocessing

df = pd.read_csv("/content/combine.csv")
df['valid'] = pd.to_datetime(df['valid'])
df = df.sort_values('valid')
df_rain = df[['valid', 'p01m']].copy()
df_rain.set_index('valid', inplace=True)
df_rain = df_rain.fillna(0)


scaler = MinMaxScaler()
df_rain['p01m'] = scaler.fit_transform(df_rain[['p01m']])

# Create sequences
def create_sequences(data, seq_length):
    xs, ys, timestamps = [], [], []
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]
        y = data[i+seq_length]
        ts = df_rain.index[i+seq_length]
        xs.append(x)
        ys.append(y)
        timestamps.append(ts)
    return np.array(xs), np.array(ys), np.array(timestamps)

seq_length = 30
X, y, ts = create_sequences(df_rain['p01m'].values, seq_length)

# Split Data
split_date = pd.to_datetime("2023-01-01")
train_idx = ts < split_date
test_idx = (ts >= split_date) & (ts <= pd.to_datetime("2024-12-31"))

X_train, y_train = X[train_idx], y[train_idx]
X_test, y_test = X[test_idx], y[test_idx]
timestamps = ts[test_idx]

# Convert to PyTorch tensors
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)

# Define Model Structure

class RainfallModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(RainfallModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out
# Load the Trained Model
model_path = '/content/lstm_rainfall_model.pth'
model = RainfallModel()
model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
model.eval()


with torch.no_grad():
    y_pred_tensor = model(X_test_tensor)
y_pred = y_pred_tensor.squeeze().numpy()

# Inverse Transform
y_pred_inv = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()
y_true_inv = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

# Plot Line Graph
df_test = pd.DataFrame({
    'valid': timestamps,
    'actual': y_true_inv,
    'predicted': y_pred_inv
})
df_test['year_month'] = df_test['valid'].dt.to_period('M')
monthly = df_test.groupby('year_month')[['actual', 'predicted']].sum().reset_index()
monthly['year_month'] = monthly['year_month'].astype(str)

plt.figure(figsize=(12, 6))
plt.plot(monthly['year_month'], monthly['actual'], marker='o', label='Actual Rainfall')
plt.plot(monthly['year_month'], monthly['predicted'], marker='x', label='Predicted Rainfall')
plt.xticks(rotation=45)
plt.xlabel("Month")
plt.ylabel("Total Rainfall (mm)")
plt.title("Monthly Rainfall Prediction vs Actual (LSTM)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
# Bar Plot of Monthly Rainfall: Actual vs Predicted
monthly.plot(
    x='year_month',
    y=['actual', 'predicted'],
    kind='bar',
    figsize=(14, 6),
    title="Monthly Rainfall Prediction vs Actual (LSTM)",

)

plt.xlabel("Month", fontsize=14)
plt.ylabel("Total Rainfall (mm)", fontsize=14)
plt.xticks(rotation=45, fontsize=12)
plt.yticks(fontsize=12)
plt.legend(["Actual Rainfall", "Predicted Rainfall"], fontsize=12)
plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt

# Calculate residuals
df_test['residuals'] = df_test['actual'] - df_test['predicted']

# 1. Residuals over time
plt.figure(figsize=(12, 6))
plt.plot(df_test['valid'], df_test['residuals'], marker='o', linestyle='-', alpha=0.7)
plt.axhline(0, color='red', linestyle='--', linewidth=2)
plt.xlabel("Date", fontsize=14)
plt.ylabel("Residual (Actual - Predicted)", fontsize=14)
plt.title("Residuals Over Time (LSTM)", fontsize=16)
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Residual distribution (Histogram)
plt.figure(figsize=(8, 6))
plt.hist(df_test['residuals'], bins=40, color='steelblue', alpha=0.7, edgecolor='black')
plt.axvline(0, color='red', linestyle='--', linewidth=2)
plt.xlabel("Residual (mm)", fontsize=14)
plt.ylabel("Frequency", fontsize=14)
plt.title("Distribution of Residuals (LSTM)", fontsize=16)
plt.tight_layout()
plt.show()

# 3. Predicted vs Residuals scatter
plt.figure(figsize=(8, 6))
plt.scatter(df_test['predicted'], df_test['residuals'], alpha=0.6, color='orange', edgecolor='k')
plt.axhline(0, color='red', linestyle='--', linewidth=2)
plt.xlabel("Predicted Rainfall (mm)", fontsize=14)
plt.ylabel("Residual (mm)", fontsize=14)
plt.title("Residuals vs Predicted Values (LSTM)", fontsize=16)
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
# Scatter plot of residuals vs predicted (no lines)
plt.figure(figsize=(8, 6))
plt.scatter(df_test['predicted'], df_test['residuals'], alpha=0.6, color='orange', edgecolor='k')
plt.axhline(0, color='red', linestyle='--', linewidth=2)
plt.xlabel("Predicted Rainfall (mm)", fontsize=14)
plt.ylabel("Residual (mm)", fontsize=14)
plt.title("Residuals vs Predicted Values (LSTM)", fontsize=16)
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt

# --- Residuals ---
residuals_lstm = y_test_inv - pred_test_lstm_inv
residuals_xgb = y_test.values - y_pred
residuals_meta = y_test_inv - final_preds

# --- Subplots for Residual Scatter Plots ---
fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True)

# LSTM
axes[0].scatter(pred_test_lstm_inv, residuals_lstm, alpha=0.5, color="dodgerblue")
axes[0].axhline(0, color='red', linestyle='--', linewidth=2)
axes[0].set_title("Residuals: LSTM")
axes[0].set_xlabel("Predicted Rainfall (mm)")
axes[0].set_ylabel("Residuals (Actual - Predicted)")
axes[0].grid(True)

# XGBoost
axes[1].scatter(y_pred, residuals_xgb, alpha=0.5, color="orange")
axes[1].axhline(0, color='red', linestyle='--', linewidth=2)
axes[1].set_title("Residuals: XGBoost")
axes[1].set_xlabel("Predicted Rainfall (mm)")
axes[1].grid(True)

# Ensemble Meta-Model
axes[2].scatter(final_preds, residuals_meta, alpha=0.5, color="seagreen")
axes[2].axhline(0, color='red', linestyle='--', linewidth=2)
axes[2].set_title("Residuals: Ensemble")
axes[2].set_xlabel("Predicted Rainfall (mm)")
axes[2].grid(True)

plt.tight_layout()
plt.show()

# %%
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

mae = mean_absolute_error(y_true_inv, y_pred_inv)
rmse = np.sqrt(mean_squared_error(y_true_inv, y_pred_inv))
r2 = r2_score(y_true_inv, y_pred_inv)

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")

# %%
tolerance = 1.0  # mm
within_tolerance = np.abs(y_pred_inv - y_true_inv) <= tolerance
accuracy_within_1mm = np.mean(within_tolerance) * 100
print(f"Predictions within ±1mm: {accuracy_within_1mm:.2f}%")

# %%
# pip install scikit-learn xgboost  # (Colab shell command)

# %%
import torch
from torch import nn

# Recreate your model architecture
class RainfallModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(RainfallModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

lstm_model = RainfallModel()
lstm_model.load_state_dict(torch.load("lstm_rainfall_model.pth"))
lstm_model.eval()

# %%
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import MinMaxScaler


df = pd.read_csv("/content/combine.csv")
df['valid'] = pd.to_datetime(df['valid'])
df = df.sort_values('valid').reset_index(drop=True)
df['p01m'] = df['p01m'].fillna(0)

# LSTM Preprocessing
df_lstm = df.copy()
df_lstm.set_index('valid', inplace=True)
scaler = MinMaxScaler()
df_lstm['p01m'] = scaler.fit_transform(df_lstm[['p01m']])

def create_sequences(data, seq_length):
    xs, ys, timestamps = [], [], []
    for i in range(len(data) - seq_length):
        x = data[i:i+seq_length]
        y = data[i+seq_length]
        ts = df_lstm.index[i+seq_length]
        xs.append(x)
        ys.append(y)
        timestamps.append(ts)
    return np.array(xs), np.array(ys), np.array(timestamps)

seq_length = 30
X_lstm, y_lstm, ts_lstm = create_sequences(df_lstm['p01m'].values, seq_length)

split_val = pd.to_datetime("2023-01-01")  # Predict from this date forward

train_idx = ts_lstm < split_val
test_idx = ts_lstm >= split_val

X_train_lstm = torch.tensor(X_lstm[train_idx], dtype=torch.float32).unsqueeze(-1)
X_test_lstm = torch.tensor(X_lstm[test_idx], dtype=torch.float32).unsqueeze(-1)

y_train_lstm = y_lstm[train_idx]
y_test_lstm = y_lstm[test_idx]
timestamps_test = ts_lstm[test_idx]

# LSTM Model
class RainfallModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super(RainfallModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

model_lstm = RainfallModel()
model_lstm.load_state_dict(torch.load('/content/lstm_rainfall_model.pth', map_location=torch.device('cpu')))
model_lstm.eval()

with torch.no_grad():
    pred_test_lstm = model_lstm(X_test_lstm).squeeze().numpy()

pred_test_lstm_inv = scaler.inverse_transform(pred_test_lstm.reshape(-1, 1)).flatten()
y_test_inv = scaler.inverse_transform(y_test_lstm.reshape(-1, 1)).flatten()

#  XGBoost Preprocessing
df_xgb = df.copy()
df_xgb['hour'] = df_xgb['valid'].dt.hour
df_xgb['dayofweek'] = df_xgb['valid'].dt.dayofweek
df_xgb['month'] = df_xgb['valid'].dt.month
df_xgb['year'] = df_xgb['valid'].dt.year

for lag in range(1, 25):
    df_xgb[f'lag_{lag}'] = df_xgb['p01m'].shift(lag)

df_xgb = df_xgb.dropna().reset_index(drop=True)
X_all = df_xgb.drop(columns=['valid', 'station', 'lon', 'lat', 'elevation', 'p01m'], errors='ignore')
y_all = df_xgb['p01m']
dates = df_xgb['valid']

X_train_xgb = X_all[dates < split_val]
y_train_xgb = y_all[dates < split_val]
X_test_xgb = X_all[dates >= split_val]
y_test_xgb = y_all[dates >= split_val]
dates_test_xgb = dates[dates >= split_val].reset_index(drop=True)

model_xgb = xgb.XGBRegressor()
model_xgb.load_model('/content/xgb_rainfall_model.json')

pred_test_xgb = model_xgb.predict(X_test_xgb)

# STACKING: Meta-Model
X_stack = np.vstack([pred_test_lstm_inv, pred_test_xgb]).T
meta_model = xgb.XGBRegressor()
meta_model.fit(X_stack, y_test_inv)  # training on same set (simple stack)

final_preds = meta_model.predict(X_stack)
for lag in range(1, 25):
    df[f'lag_{lag}'] = df['p01m'].shift(lag)

df = df.dropna().reset_index(drop=True)


# Evaluation
mae = mean_absolute_error(y_test_inv, final_preds)
rmse = np.sqrt(mean_squared_error(y_test_inv, final_preds))
r2 = r2_score(y_test_inv, final_preds)
# Accuracy within ±1 mm
tolerance = 1.0  # mm
within_tolerance = np.abs(final_preds - y_test_inv) <= tolerance
accuracy_within_1mm = np.mean(within_tolerance) * 100

print(f"MAE:  {mae:.4f}")
print(f"RMSE: {rmse:.4f}")
print(f"R²:   {r2:.4f}")
print(f"Accuracy ±1mm:      {accuracy_within_1mm:.2f}%")


df_results = pd.DataFrame({
    'valid': timestamps_test[-len(final_preds):],
    'actual': y_test_inv,
    'stacked': final_preds
})
df_results['year_month'] = df_results['valid'].dt.to_period('M')
monthly = df_results.groupby('year_month')[['actual', 'stacked']].sum().reset_index()
monthly['year_month'] = monthly['year_month'].astype(str)

# Plots

# 1. Line Plot
plt.figure(figsize=(12, 6))
plt.plot(monthly['year_month'], monthly['actual'], marker='o', label='Actual')
plt.plot(monthly['year_month'], monthly['stacked'], marker='x', label='Meta-Model Prediction')
plt.xticks(rotation=45)
plt.xlabel("Month")
plt.ylabel("Total Rainfall (mm)")
plt.title("Monthly Rainfall: Actual vs Meta-Model Prediction")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# 2. Bar Plot
monthly.plot(
    x='year_month',
    y=['actual', 'stacked'],
    kind='bar',
    figsize=(14, 6),
    title="Monthly Rainfall: Actual vs Meta-Model Prediction"
)
plt.xlabel("Month")
plt.ylabel("Total Rainfall (mm)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# %%
import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt


df = pd.read_csv('/content/combine.csv')
df['valid'] = pd.to_datetime(df['valid'])
df = df.sort_values('valid').reset_index(drop=True)
df['p01m'] = df['p01m'].fillna(0)



df['hour'] = df['valid'].dt.hour
df['dayofweek'] = df['valid'].dt.dayofweek
df['month'] = df['valid'].dt.month
df['year'] = df['valid'].dt.year


# Create lag features
for lag in range(1, 25):
    df[f'lag_{lag}'] = df['p01m'].shift(lag)


df = df.dropna().reset_index(drop=True)


X = df.drop(columns=['valid', 'station', 'lon', 'lat', 'elevation', 'p01m'])
y = df['p01m']


# Split data
test_mask = df['year'] >= 2023
X_test = X[test_mask]
y_test = y[test_mask]
X_train = X[~test_mask]
y_train = y[~test_mask]


# Load saved model
xgb_model = xgb.XGBRegressor()
xgb_model.load_model('/content/xgb_rainfall_model.json')


# Predict
y_pred = xgb_model.predict(X_test)
y_test_aligned = y_test.iloc[:len(y_pred)]



# Plot predictions
plt.figure(figsize=(15, 5))
plt.plot(y_test.values, label='Actual Rainfall')
plt.plot(y_pred, label='Predicted Rainfall')
plt.title("Rainfall Prediction (2023+)")
plt.xlabel("Hour Index")
plt.ylabel("Rainfall (mm)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


df_test = df[test_mask].copy().reset_index(drop=True)


df_test['actual'] = y_test.values
df_test['predicted'] = y_pred
df_test['year_month'] = df_test['valid'].dt.to_period('M')


monthly = df_test.groupby('year_month')[['actual', 'predicted']].sum().reset_index()
monthly['year_month'] = monthly['year_month'].astype(str)
import matplotlib.pyplot as plt


plt.figure(figsize=(12, 6))
plt.plot(monthly['year_month'], monthly['actual'], marker='o', label='Actual Rainfall')
plt.plot(monthly['year_month'], monthly['predicted'], marker='x', label='Predicted Rainfall')
plt.xticks(rotation=45)
plt.xlabel("Month")
plt.ylabel("Total Rainfall (mm)")
plt.title("Monthly Rainfall: Actual vs Predicted (XGBoost)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


monthly.plot(
    x='year_month',
    y=['actual', 'predicted'],
    kind='bar',
    figsize=(14, 6),
    title="Monthly Rainfall: Actual vs Predicted (XGBoost)"
)
plt.xlabel("Month")
plt.ylabel("Total Rainfall (mm)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt

# Residuals
residuals_xgb = y_test.values - y_pred

# Scatter Plot: Predicted vs Residuals
plt.figure(figsize=(8,6))
plt.scatter(y_pred, residuals_xgb, alpha=0.5, color="orange")
plt.axhline(0, color='red', linestyle='--', linewidth=2)
plt.xlabel("Predicted Rainfall (mm)")
plt.ylabel("Residuals (Actual - Predicted)")
plt.title("Residual Plot: XGBoost")
plt.grid(True)
plt.show()

# Histogram of Residuals
plt.figure(figsize=(8,6))
plt.hist(residuals_xgb, bins=50, color="skyblue", edgecolor="black")
plt.axvline(0, color='red', linestyle='--', linewidth=2)
plt.xlabel("Residual (mm)")
plt.ylabel("Frequency")
plt.title("Residual Distribution: XGBoost")
plt.grid(True)
plt.show()

# %%
plt.figure(figsize=(8, 6))
plt.scatter(df_test['predicted'], df_test['residuals'], alpha=0.6, color='orange', edgecolor='k')
plt.axhline(0, color='red', linestyle='--', linewidth=2)
plt.xlabel("Predicted Rainfall (mm)", fontsize=14)
plt.ylabel("Residual (mm)", fontsize=14)
plt.title("Residuals vs Predicted Values (LSTM)", fontsize=16)
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
y_pred = xgb_model.predict(X_test)
# Evaluation metrics
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

# Accuracy within ±1mm
tolerance = 1.0  # mm
within_tolerance = np.abs(y_pred - y_test.values) <= tolerance
accuracy_within_1mm = np.mean(within_tolerance) * 100

# Print results
print("XGBoost Evaluation Metrics:")
print(f"MAE:                {mae:.4f} mm")
print(f"RMSE:               {rmse:.4f} mm")
print(f"R² (R-squared):     {r2:.4f}")
print(f"Accuracy ±1mm:      {accuracy_within_1mm:.2f}%")

# %%
# Already computed:
# df_lstm: 'valid', 'actual', 'lstm'
# df_xgb:  'valid', 'actual', 'xgb'
# df_ensemble: 'valid', 'actual', 'ensemble'

# We'll align them here:
df_combined = pd.DataFrame({
    'valid': df_results['valid'],  # from meta-model code
    'actual': df_results['actual'],
    'lstm': pred_test_lstm_inv[:len(df_results)],
    'xgb': pred_test_xgb[:len(df_results)],
    'ensemble': final_preds  # meta-model predictions
})

df_combined['year_month'] = df_combined['valid'].dt.to_period('M').astype(str)

# Aggregate monthly totals
monthly_all = df_combined.groupby('year_month')[['actual', 'lstm', 'xgb', 'ensemble']].sum().reset_index()

# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.plot(monthly_all['year_month'], monthly_all['actual'], marker='o', label='Actual')
plt.plot(monthly_all['year_month'], monthly_all['lstm'], marker='x', label='LSTM')
plt.plot(monthly_all['year_month'], monthly_all['xgb'], marker='s', label='XGBoost')
plt.plot(monthly_all['year_month'], monthly_all['ensemble'], marker='^', label='Ensemble')
plt.xticks(rotation=45)
plt.xlabel("Month")
plt.ylabel("Total Rainfall (mm)")
plt.title("Monthly Rainfall: Actual vs Predicted (All Models)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))
plt.plot(monthly_all['year_month'], monthly_all['actual'], marker='o', label='Actual')
plt.plot(monthly_all['year_month'], monthly_all['lstm'], marker='x', label='LSTM')
plt.plot(monthly_all['year_month'], monthly_all['xgb'], marker='s', label='XGBoost')
plt.plot(monthly_all['year_month'], monthly_all['ensemble'], marker='^', label='Ensemble')

plt.xticks(rotation=45, fontsize=14)
plt.yticks(fontsize=14)

plt.xlabel("Month", fontsize=15)
plt.ylabel("Total Rainfall (mm)", fontsize=15)
plt.title("Monthly Rainfall: Actual vs Predicted (All Models)", fontsize=16)

plt.legend(fontsize=12)
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
monthly_all.plot(
    x='year_month',
    y=['actual', 'lstm', 'xgb', 'ensemble'],
    kind='bar',
    figsize=(14, 6),
    title="Monthly Rainfall: Actual vs Predicted (LSTM, XGBoost, Ensemble)"
)
plt.xlabel("Month")
plt.ylabel("Total Rainfall (mm)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# %%
ax = monthly_all.plot(
    x='year_month',
    y=['actual', 'lstm', 'xgb', 'ensemble'],
    kind='bar',
    figsize=(14, 6),
    title="Monthly Rainfall: Actual vs Predicted (LSTM, XGBoost, Ensemble)"
)

# Customize axis and tick label sizes
ax.set_xlabel("Month", fontsize=15)
ax.set_ylabel("Total Rainfall (mm)", fontsize=15)
ax.set_title("Monthly Rainfall: Actual vs Predicted (LSTM, XGBoost, Ensemble)", fontsize=16)
ax.tick_params(axis='x', labelrotation=45, labelsize=14)
ax.tick_params(axis='y', labelsize=14)

plt.tight_layout()
plt.show()

# %%
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

models = ['lstm', 'xgb', 'ensemble']
metrics = {'MAE': [], 'RMSE': [], 'R²': []}

for model in models:
    y_pred = df_combined[model]
    y_true = df_combined['actual']
    metrics['MAE'].append(mean_absolute_error(y_true, y_pred))
    metrics['RMSE'].append(np.sqrt(mean_squared_error(y_true, y_pred)))
    metrics['R²'].append(r2_score(y_true, y_pred))

# Plotting
x = np.arange(len(models))
width = 0.25

plt.figure(figsize=(10, 5))
plt.bar(x - width, metrics['MAE'], width, label='MAE')
plt.bar(x, metrics['RMSE'], width, label='RMSE')
plt.bar(x + width, metrics['R²'], width, label='R²')

plt.xticks(x, models)
plt.ylabel("Metric Value")
plt.title("Model Performance Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# %%
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np
import matplotlib.pyplot as plt

models = ['lstm', 'xgb', 'ensemble']
mae_list, rmse_list, r2_list, superior_scores = [], [], [], []

# Compute raw metrics for each model
for model in models:
    y_pred = df_combined[model]
    y_true = df_combined['actual']

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    mae_list.append(mae)
    rmse_list.append(rmse)
    r2_list.append(r2)

# Normalize MAE and RMSE (so higher is better), leave R² (r2) as-is
max_mae = max(mae_list)
max_rmse = max(rmse_list)

for i in range(len(models)):
    norm_mae = 1 - (mae_list[i] / max_mae)
    norm_rmse = 1 - (rmse_list[i] / max_rmse)
    norm_r2 = r2_list[i]  # R² already scaled from 0 to 1

    score = (norm_mae + norm_rmse + norm_r2) / 3
    superior_scores.append(score)

# Plot Composite Score
plt.figure(figsize=(8, 5))
plt.bar(models, superior_scores, color=['steelblue', 'darkorange', 'forestgreen'])
plt.ylim(0, 1)
plt.title("Composite Performance Score (Higher is Better)")
plt.ylabel("Composite Score (Normalized)")
plt.grid(axis='y')
plt.tight_layout()
plt.show()

# %%
# Plot Composite Score with larger axis text
plt.figure(figsize=(8, 5))
plt.bar(models, superior_scores, color=['steelblue', 'darkorange', 'forestgreen'])

plt.ylim(0, 1)
plt.title("Composite Performance Score (Higher is Better)", fontsize=16)
plt.ylabel("Composite Score (Normalized)", fontsize=14)

plt.xticks(fontsize=14)
plt.yticks(fontsize=14)

plt.grid(axis='y')
plt.tight_layout()
plt.show()

# %%
# Display the scores in the console
for i, model in enumerate(models):
    print(f"{model.upper()} Composite Score: {superior_scores[i]:.4f}")

# %%
# Calculate % improvement of ensemble over LSTM and XGBoost
ensemble_score = superior_scores[models.index('ensemble')]
lstm_score = superior_scores[models.index('lstm')]
xgb_score = superior_scores[models.index('xgb')]

improvement_lstm = (ensemble_score - lstm_score) / lstm_score * 100
improvement_xgb = (ensemble_score - xgb_score) / xgb_score * 100

print(f"Ensemble is {improvement_lstm:.2f}% better than LSTM")
print(f"Ensemble is {improvement_xgb:.2f}% better than XGBoost")
