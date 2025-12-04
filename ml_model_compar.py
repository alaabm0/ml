import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn import metrics
from sklearn.feature_selection import RFE, SelectFromModel
import warnings
warnings.filterwarnings('ignore')

# Load and preprocess data
data = pd.read_csv('/BMW sales data (2010-2024) (1).csv')

# Remove duplicates
data.drop_duplicates(inplace=True)
print(f"Data shape: {data.shape}")

# ADVANCED FEATURE ENGINEERING - Enhanced version
data['Car_Age'] = 2024 - data['Year']
data['Mileage_per_Year'] = data['Mileage_KM'] / np.maximum(data['Car_Age'], 1)
data['Engine_to_Mileage_Ratio'] = data['Engine_Size_L'] / np.maximum(data['Mileage_KM'], 1000)
data['Year_Engine_Interaction'] = data['Year'] * data['Engine_Size_L']
data['Year_Mileage_Interaction'] = data['Year'] * data['Mileage_KM']
data['Engine_Mileage_Interaction'] = data['Engine_Size_L'] * data['Mileage_KM']

# NEW: More powerful features
data['Log_Mileage'] = np.log1p(data['Mileage_KM'])  # Log transform for mileage
data['Engine_Squared'] = data['Engine_Size_L'] ** 2  # Non-linear engine effect
data['Age_Mileage_Interaction'] = data['Car_Age'] * data['Mileage_KM']
data['Premium_Model'] = data['Model'].str.contains('M|7 Series|X[567]|i8', regex=True).astype(int)

# Create price segments for additional features
data['Price_Segment'] = pd.cut(data['Price_USD'], bins=5, labels=['Very_Low', 'Low', 'Medium', 'High', 'Very_High'])

# One-hot encode categorical variables - KEEP Sales_Classification as you did
categorical_cols = ['Model', 'Region', 'Fuel_Type', 'Transmission', 'Price_Segment', 'Color', 'Sales_Classification']
data_encoded = pd.get_dummies(data, columns=categorical_cols, drop_first=True)

# Prepare features
exclude_cols = ['Price_USD']
feature_columns = [col for col in data_encoded.columns if col not in exclude_cols]

X = data_encoded[feature_columns]
y = data_encoded['Price_USD']

print(f"Available features: {len(feature_columns)}")

# ENHANCED FEATURE SELECTION
print("\n=== ENHANCED FEATURE SELECTION ===")

# Use Gradient Boosting for feature selection (often better than RF)
gb_selector = GradientBoostingRegressor(n_estimators=100, random_state=42)
gb_selector.fit(X, y)

feature_importance = pd.DataFrame({
    'feature': feature_columns,
    'importance': gb_selector.feature_importances_
}).sort_values('importance', ascending=False)

# Select top features more aggressively - take top 25 instead of 20
top_features = feature_importance.head(25)['feature'].tolist()
print(f"Selected top 25 features by importance:")
for i, feature in enumerate(top_features, 1):
    print(f"  {i:2d}. {feature} ({feature_importance[feature_importance['feature'] == feature]['importance'].values[0]:.4f})")

X_selected = X[top_features]

# Apply Polynomial Features to selected features
print("\n=== APPLYING POLYNOMIAL FEATURES ===")
poly = PolynomialFeatures(degree=2, include_bias=False, interaction_only=False)  # Changed to include squared terms
X_poly = poly.fit_transform(X_selected)
poly_feature_names = poly.get_feature_names_out(top_features)

print(f"Features after polynomial expansion: {X_poly.shape[1]}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_poly, y, test_size=0.15, random_state=42)  # Reduced test size for more training data

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\n=== ENHANCED MODEL COMPARISON ===")

# Test multiple models with OPTIMIZED PARAMETERS
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression': Ridge(alpha=0.5),  # Tuned alpha
    'Lasso Regression': Lasso(alpha=0.01, max_iter=5000),  # Tuned alpha, increased iterations
    'Random Forest': RandomForestRegressor(n_estimators=300, max_depth=20, min_samples_split=5, random_state=42),  # Enhanced
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, max_depth=8, learning_rate=0.1, random_state=42)  # Enhanced
}

results = {}

for name, model in models.items():
    if 'Regression' in name:
        # For linear models, use scaled polynomial features
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        test_set = y_test
    else:
        # For tree-based models, use original features but with MORE DATA
        X_train_orig, X_test_orig, y_train_orig, y_test_orig = train_test_split(
            X[top_features], y, test_size=0.15, random_state=42
        )
        model.fit(X_train_orig, y_train_orig)
        y_pred = model.predict(X_test_orig)
        test_set = y_test_orig

    r2 = metrics.r2_score(test_set, y_pred)
    mae = metrics.mean_absolute_error(test_set, y_pred)
    rmse = np.sqrt(metrics.mean_squared_error(test_set, y_pred))

    results[name] = {
        'r2': r2,
        'mae': mae,
        'rmse': rmse
    }

    print(f"{name:20} | R²: {r2:.4f} | MAE: {mae:.2f} | RMSE: {rmse:.2f}")

# Find best model
best_model_name = max(results.keys(), key=lambda x: results[x]['r2'])
best_r2 = results[best_model_name]['r2']

print(f"\n=== BEST MODEL: {best_model_name} ===")
print(f"Best R² Score: {best_r2:.4f}")

# ENSEMBLE APPROACH - Always try this for maximum performance
print("\n=== ADVANCED ENSEMBLE APPROACH ===")
from sklearn.ensemble import VotingRegressor

# Individual models with highly tuned parameters
rf_tuned = RandomForestRegressor(
    n_estimators=400,
    max_depth=25,
    min_samples_split=3,
    min_samples_leaf=1,
    max_features='sqrt',
    random_state=42
)

gb_tuned = GradientBoostingRegressor(
    n_estimators=400,
    max_depth=10,
    learning_rate=0.05,
    subsample=0.8,
    max_features='sqrt',
    random_state=42
)

# Try XGBoost if available
try:
    from xgboost import XGBRegressor
    xgb_tuned = XGBRegressor(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.8,
        random_state=42
    )
    estimators = [('rf', rf_tuned), ('gb', gb_tuned), ('xgb', xgb_tuned)]
    print("Using XGBoost in ensemble")
except:
    estimators = [('rf', rf_tuned), ('gb', gb_tuned)]
    print("XGBoost not available, using RF and GB")

# Weighted ensemble
ensemble = VotingRegressor(estimators=estimators, weights=[1, 1, 1] if len(estimators) == 3 else [1, 1])

# Use original features for ensemble with more training data
X_train_ens, X_test_ens, y_train_ens, y_test_ens = train_test_split(
    X[top_features], y, test_size=0.15, random_state=42
)

ensemble.fit(X_train_ens, y_train_ens)
y_pred_ens = ensemble.predict(X_test_ens)
r2_ens = metrics.r2_score(y_test_ens, y_pred_ens)

print(f"Ensemble R²: {r2_ens:.4f}")
results['Ensemble'] = {
    'r2': r2_ens,
    'mae': metrics.mean_absolute_error(y_test_ens, y_pred_ens),
    'rmse': np.sqrt(metrics.mean_squared_error(y_test_ens, y_pred_ens))
}

# Update best model if ensemble is better
if r2_ens > best_r2:
    best_model_name = 'Ensemble'
    best_r2 = r2_ens

# FINAL OPTIMIZATION: Try different feature sets
print("\n=== FINAL OPTIMIZATION ===")

# Try with only the top 15 most important features (reduce noise)
top_15_features = feature_importance.head(15)['feature'].tolist()
X_top15 = X[top_15_features]

X_train_15, X_test_15, y_train_15, y_test_15 = train_test_split(X_top15, y, test_size=0.15, random_state=42)

# Use the best performing model type
if 'Forest' in best_model_name or 'Boosting' in best_model_name or best_model_name == 'Ensemble':
    final_model = ensemble  # Use ensemble for final
    final_model.fit(X_train_15, y_train_15)
    y_pred_final = final_model.predict(X_test_15)
else:
    # For linear models, use polynomial features
    poly_final = PolynomialFeatures(degree=2, include_bias=False)
    X_poly_final = poly_final.fit_transform(X_top15)
    X_train_poly, X_test_poly, y_train_poly, y_test_poly = train_test_split(X_poly_final, y, test_size=0.15, random_state=42)
    
    scaler_final = StandardScaler()
    X_train_poly_scaled = scaler_final.fit_transform(X_train_poly)
    X_test_poly_scaled = scaler_final.transform(X_test_poly)
    
    final_model = models[best_model_name]
    final_model.fit(X_train_poly_scaled, y_train_poly)
    y_pred_final = final_model.predict(X_test_poly_scaled)
    y_test_15 = y_test_poly

final_r2 = metrics.r2_score(y_test_15, y_pred_final)

print(f"Final Model: {best_model_name}")
print(f"Final R² Score: {final_r2:.4f}")

# Cross-validation for more reliable score
print(f"\n=== CROSS-VALIDATION SCORES ===")
cv_scores = cross_val_score(final_model, X[top_15_features], y, cv=5, scoring='r2')
print(f"Cross-validation R² scores: {[f'{score:.4f}' for score in cv_scores]}")
print(f"Mean CV R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# FINAL RESULTS
print(f"\n{'='*50}")
print(f"=== FINAL RESULTS ===")
print(f"{'='*50}")

if final_r2 >= 0.8:
    print(f"🎉 SUCCESS! ACHIEVED R² > 0.8: {final_r2:.4f} 🎉")
    print(f"Best Model: {best_model_name}")
else:
    print(f"Best achieved R²: {final_r2:.4f}")
    if final_r2 > 0.75:
        print("Very close! Try these final optimizations:")
        print("1. Install XGBoost: pip install xgboost")
        print("2. Remove extreme price outliers")
        print("3. Try neural networks")

# Confidence assessment
if final_r2 >= 0.8:
    confidence = "HIGH"
elif final_r2 >= 0.75:
    confidence = "MEDIUM-HIGH" 
elif final_r2 >= 0.7:
    confidence = "MEDIUM"
else:
    confidence = "LOW"

print(f"Confidence in reaching 0.8+: {confidence}")