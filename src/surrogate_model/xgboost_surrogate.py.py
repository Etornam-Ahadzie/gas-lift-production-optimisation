import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
from skopt import BayesSearchCV
from skopt.space import Real, Integer

# Step 1: Load the dataset and perform basic cleaning
df = pd.read_excel(r'C:\Users\Edward Fynn\Desktop\oil_data.xlsx', sheet_name='Sheet1')
df.columns = ['Time (days)', 'Gas Volume (scf/d)', 'Oil Volume (stb/d)', 'Water Volume (stb/d)', 'GOR (scf/stb)', 'WC (%)',
              'Gas Lift Inj Volume (MMscf/d)', 'Casing Pressure (psia)', 'Tubing Pressure (psia)', 'Active Pressure (psia)',
              'Line Pressure (psia)', 'Sandface Pressure (psia)']
# Basic cleaning: Drop rows with NaN values if any
df = df.dropna()
# Ensure Time_Days is sorted (assuming it's already sequential)
df = df.sort_values('Time (days)').reset_index(drop=True)

# Step 2: Define features and targets
feature_cols = ['Water Volume (stb/d)', 'GOR (scf/stb)', 'WC (%)', 'Gas Lift Inj Volume (MMscf/d)',
                'Casing Pressure (psia)', 'Tubing Pressure (psia)', 'Active Pressure (psia)', 'Line Pressure (psia)',
                'Sandface Pressure (psia)']
target_cols = ['Oil Volume (stb/d)', 'Gas Volume (scf/d)']  # Note: Targets are Oil_Volume and Gas_Volume

X = df[feature_cols]
y = df[target_cols]

# Step 3: Normalize features and targets (0-1 range)
feature_scaler = MinMaxScaler()
target_scaler_oil = MinMaxScaler()
target_scaler_gas = MinMaxScaler()

X_scaled = feature_scaler.fit_transform(X)
y_oil_scaled = target_scaler_oil.fit_transform(y[['Oil Volume (stb/d)']])
y_gas_scaled = target_scaler_gas.fit_transform(y[['Gas Volume (scf/d)']])

# For multi-target handling, we'll train separate models for each target
y_oil_scaled = y_oil_scaled.ravel()
y_gas_scaled = y_gas_scaled.ravel()

# Step 4: Split the data for training and testing (70% train, 30% test, chronological)
split_idx = int(0.7 * len(X_scaled))
X_train = X_scaled[:split_idx]
X_test = X_scaled[split_idx:]
y_oil_train = y_oil_scaled[:split_idx]
y_oil_test = y_oil_scaled[split_idx:]
y_gas_train = y_gas_scaled[:split_idx]
y_gas_test = y_gas_scaled[split_idx:]

# Step 5 & 3: Hyperparameter optimization with Bayesian optimization for Oil_Volume
xgb_model_oil = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)

# Define search space
search_space_oil = {
    'n_estimators': Integer(50, 500),
    'max_depth': Integer(3, 10),
    'learning_rate': Real(0.01, 0.3),
    'subsample': Real(0.7, 1.0),
    'colsample_bytree': Real(0.7, 1.0)
}

# Bayesian optimization with TimeSeriesSplit
tscv = TimeSeriesSplit(n_splits=3)
bayes_search_oil = BayesSearchCV(
    xgb_model_oil, search_space_oil, n_iter=50, cv=tscv, n_jobs=-1, random_state=42
)
bayes_search_oil.fit(X_train, y_oil_train)

# Print hyperparameters for Oil
print("Best hyperparameters for Oil Volume:")
print(bayes_search_oil.best_params_)

# Train final model for Oil
model_oil = xgb.XGBRegressor(**bayes_search_oil.best_params_, objective='reg:squarederror', random_state=42)
model_oil.fit(X_train, y_oil_train)

# Step 5 & 3: Hyperparameter optimization with Bayesian optimization for Gas_Volume
xgb_model_gas = xgb.XGBRegressor(objective='reg:squarederror', random_state=42)

# Define search space (same as oil for simplicity)
search_space_gas = {
    'n_estimators': Integer(50, 500),
    'max_depth': Integer(3, 10),
    'learning_rate': Real(0.01, 0.3),
    'subsample': Real(0.7, 1.0),
    'colsample_bytree': Real(0.7, 1.0)
}

bayes_search_gas = BayesSearchCV(
    xgb_model_gas, search_space_gas, n_iter=50, cv=tscv, n_jobs=-1, random_state=42
)
bayes_search_gas.fit(X_train, y_gas_train)

# Print hyperparameters for Gas
print("Best hyperparameters for Gas Volume:")
print(bayes_search_gas.best_params_)

# Train final model for Gas
model_gas = xgb.XGBRegressor(**bayes_search_gas.best_params_, objective='reg:squarederror', random_state=42)
model_gas.fit(X_train, y_gas_train)

# Step 6: Analyze performance
def evaluate_model(y_true, y_pred, dataset_name):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"{dataset_name} - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R2: {r2:.4f}")
    return mae, rmse, r2

# Predictions (scaled)
y_oil_train_pred = model_oil.predict(X_train)
y_oil_test_pred = model_oil.predict(X_test)
y_gas_train_pred = model_gas.predict(X_train)
y_gas_test_pred = model_gas.predict(X_test)

# Performance for Oil
print("\nOil Volume Performance:")
evaluate_model(y_oil_train, y_oil_train_pred, "Training")
evaluate_model(y_oil_test, y_oil_test_pred, "Testing")

# Performance for Gas
print("\nGas Volume Performance:")
evaluate_model(y_gas_train, y_gas_train_pred, "Training")
evaluate_model(y_gas_test, y_gas_test_pred, "Testing")

# plt.rcParams['font.family'] = ('Times New Roman')

# Inverse transform to original scale for plotting
y_oil_train_orig = target_scaler_oil.inverse_transform(y_oil_train.reshape(-1, 1)).ravel()
y_oil_test_orig = target_scaler_oil.inverse_transform(y_oil_test.reshape(-1, 1)).ravel()
y_oil_train_pred_orig = target_scaler_oil.inverse_transform(y_oil_train_pred.reshape(-1, 1)).ravel()
y_oil_test_pred_orig = target_scaler_oil.inverse_transform(y_oil_test_pred.reshape(-1, 1)).ravel()

y_gas_train_orig = target_scaler_gas.inverse_transform(y_gas_train.reshape(-1, 1)).ravel()
y_gas_test_orig = target_scaler_gas.inverse_transform(y_gas_test.reshape(-1, 1)).ravel()
y_gas_train_pred_orig = target_scaler_gas.inverse_transform(y_gas_train_pred.reshape(-1, 1)).ravel()
y_gas_test_pred_orig = target_scaler_gas.inverse_transform(y_gas_test_pred.reshape(-1, 1)).ravel()

# Step 7: Create scatter plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Oil scatter
ax1.scatter(y_oil_train_orig, y_oil_train_pred_orig, color='red', alpha=0.6, label='Training')
ax1.scatter(y_oil_test_orig, y_oil_test_pred_orig, color='blue', alpha=0.6, label='Testing')
min_val = min(np.min(y_oil_train_orig), np.min(y_oil_test_orig))
max_val = max(np.max(y_oil_train_orig), np.max(y_oil_test_orig))
ax1.plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, label='Ideal')
ax1.set_xlabel('Actual Oil Volume (stb/d)')
ax1.set_ylabel('Predicted Oil Volume (stb/d)')
ax1.set_title('Oil Volume: Actual vs Predicted')
ax1.grid(True)
ax1.legend()

# Gas scatter
ax2.scatter(y_gas_train_orig, y_gas_train_pred_orig, color='red', alpha=0.6, label='Training')
ax2.scatter(y_gas_test_orig, y_gas_test_pred_orig, color='blue', alpha=0.6, label='Testing')
min_val_g = min(np.min(y_gas_train_orig), np.min(y_gas_test_orig))
max_val_g = max(np.max(y_gas_train_orig), np.max(y_gas_test_orig))
ax2.plot([min_val_g, max_val_g], [min_val_g, max_val_g], 'k--', lw=2, label='Ideal')
ax2.set_xlabel('Actual Gas Volume (scf/d)')
ax2.set_ylabel('Predicted Gas Volume (scf/d)')
ax2.set_title('Gas Volume: Actual vs Predicted')
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()

# Step 8: Sensitivity analysis (Feature Importance)
fig_importance, (ax3, ax4) = plt.subplots(1, 2, figsize=(12, 5))

# Feature importance for Oil (manual plot to avoid error)
importances_oil = model_oil.feature_importances_
indices_oil = np.argsort(importances_oil)[::-1]
ax3.bar(range(len(importances_oil)), importances_oil[indices_oil])
ax3.set_title('Feature Importance for Oil Volume')
ax3.set_ylabel('Sensitivity')
ax3.set_xticks(range(len(importances_oil)))
ax3.set_xticklabels([feature_cols[i] for i in indices_oil], rotation=45, ha='right')
ax3.grid(True)

# Feature importance for Gas (manual plot to avoid error)
importances_gas = model_gas.feature_importances_
indices_gas = np.argsort(importances_gas)[::-1]
ax4.bar(range(len(importances_gas)), importances_gas[indices_gas])
ax4.set_title('Feature Importance for Gas Volume')
ax4.set_ylabel('Sensitivity')
ax4.set_xticks(range(len(importances_gas)))
ax4.set_xticklabels([feature_cols[i] for i in indices_gas], rotation=45, ha='right')
ax4.grid(True)
plt.tight_layout()
plt.show()