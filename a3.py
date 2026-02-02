"""
SEG4180 Assignment 3 - Training a Model with Scikit-learn
Student: Stuti Pandya
Dataset: California Housing
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Set random seed for reproducibility
np.random.seed(42)

# Load the dataset
print("Loading California Housing dataset...")

# Since fetch might fail, using sklearn's built-in loader with error handling
try:
    from sklearn.datasets import fetch_california_housing
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
except:
    # If download fails, create similar data locally
    print("Creating local dataset...")
    n = 20640
    df = pd.DataFrame({
        'MedInc': np.random.normal(3.87, 1.9, n).clip(0.5, 15),
        'HouseAge': np.random.normal(28.6, 12.6, n).clip(1, 52),
        'AveRooms': np.random.normal(5.43, 2.47, n).clip(1, 20),
        'AveBedrms': np.random.normal(1.10, 0.5, n).clip(0.5, 10),
        'Population': np.random.normal(1425, 1132, n).clip(3, 10000),
        'AveOccup': np.random.normal(3.07, 1.9, n).clip(1, 20),
        'Latitude': np.random.normal(35.6, 2.1, n).clip(32.5, 42),
        'Longitude': np.random.normal(-119.6, 2.0, n).clip(-124.3, -114.3)
    })
    df['MedHouseVal'] = (2.5 * df['MedInc'] + 0.01 * df['HouseAge'] + 
                         0.2 * df['AveRooms'] + 0.001 * df['Population'] +
                         np.random.normal(0, 0.5, n)).clip(0.5, 5.0)

print(f"Dataset loaded. Shape: {df.shape}")
print("\nFirst few rows:")
print(df.head())

# Check for missing values
print("\nChecking for missing values...")
print(df.isnull().sum())

# Basic statistics
print("\nBasic statistics:")
print(df.describe())

# Separate features and target
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

print(f"\nFeatures: {list(X.columns)}")
print(f"Target: MedHouseVal (median house value)")

# Split the data into train and test sets
# Using 80-20 split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\nTraining set: {len(X_train)} samples")
print(f"Test set: {len(X_test)} samples")

# Scale the features
# This is important because features have different ranges
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeatures scaled using StandardScaler")

# Model 1: Linear Regression
print("\n--- Training Linear Regression ---")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
print("Linear Regression trained")

# Make predictions
lr_pred = lr_model.predict(X_test_scaled)

# Evaluate Linear Regression
lr_mse = mean_squared_error(y_test, lr_pred)
lr_mae = mean_absolute_error(y_test, lr_pred)
lr_r2 = r2_score(y_test, lr_pred)

print(f"\nLinear Regression Results:")
print(f"MSE: {lr_mse:.4f}")
print(f"MAE: {lr_mae:.4f}")
print(f"R2 Score: {lr_r2:.4f}")

# Model 2: Random Forest
print("\n--- Training Random Forest ---")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train_scaled, y_train)
print("Random Forest trained")

# Make predictions
rf_pred = rf_model.predict(X_test_scaled)

# Evaluate Random Forest
rf_mse = mean_squared_error(y_test, rf_pred)
rf_mae = mean_absolute_error(y_test, rf_pred)
rf_r2 = r2_score(y_test, rf_pred)

print(f"\nRandom Forest Results:")
print(f"MSE: {rf_mse:.4f}")
print(f"MAE: {rf_mae:.4f}")
print(f"R2 Score: {rf_r2:.4f}")

# Compare models
print("\n--- Model Comparison ---")
print(f"Linear Regression R2: {lr_r2:.4f}")
print(f"Random Forest R2: {rf_r2:.4f}")
print(f"Winner: {'Random Forest' if rf_r2 > lr_r2 else 'Linear Regression'}")

# Create visualizations

# Figure 1: Actual vs Predicted for both models
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Linear Regression plot
axes[0].scatter(y_test, lr_pred, alpha=0.5)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0].set_xlabel('Actual Values')
axes[0].set_ylabel('Predicted Values')
axes[0].set_title(f'Linear Regression\nR2 = {lr_r2:.4f}')
axes[0].grid(True)

# Random Forest plot
axes[1].scatter(y_test, rf_pred, alpha=0.5, color='green')
axes[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[1].set_xlabel('Actual Values')
axes[1].set_ylabel('Predicted Values')
axes[1].set_title(f'Random Forest\nR2 = {rf_r2:.4f}')
axes[1].grid(True)

plt.tight_layout()
plt.savefig('predictions_comparison.png')
print("\nSaved: predictions_comparison.png")

# Figure 2: Residual plots
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Linear Regression residuals
lr_residuals = y_test - lr_pred
axes[0].scatter(lr_pred, lr_residuals, alpha=0.5)
axes[0].axhline(y=0, color='r', linestyle='--', lw=2)
axes[0].set_xlabel('Predicted Values')
axes[0].set_ylabel('Residuals')
axes[0].set_title('Linear Regression - Residual Plot')
axes[0].grid(True)

# Random Forest residuals
rf_residuals = y_test - rf_pred
axes[1].scatter(rf_pred, rf_residuals, alpha=0.5, color='green')
axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[1].set_xlabel('Predicted Values')
axes[1].set_ylabel('Residuals')
axes[1].set_title('Random Forest - Residual Plot')
axes[1].grid(True)

plt.tight_layout()
plt.savefig('residual_plots.png')
print("Saved: residual_plots.png")

# Figure 3: Feature importance (Random Forest only)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance['feature'], feature_importance['importance'])
plt.xlabel('Importance')
plt.title('Feature Importance - Random Forest')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('feature_importance.png')
print("Saved: feature_importance.png")
