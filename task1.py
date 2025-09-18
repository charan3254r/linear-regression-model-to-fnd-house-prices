# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ------------------------
# Load your dataset
# ------------------------
# Example: if your dataset is a CSV file named 'house_price_dataset.csv'
# Columns expected: 'square_feet', 'bedrooms', 'bathrooms', 'price'
df = pd.read_csv("house_price_dataset.csv")

# ------------------------
# Preprocessing
# ------------------------
# Select features (independent variables) and target (dependent variable)
X = df[['square_feet', 'bedrooms', 'bathrooms']]
y = df['price']

# Split data into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------------
# Train Linear Regression Model
# ------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ------------------------
# Make Predictions
# ------------------------
y_pred = model.predict(X_test)

# ------------------------
# Evaluate Model
# ------------------------
print("Model Coefficients:", model.coef_)
print("Intercept:", model.intercept_)
print("Mean Squared Error (MSE):", mean_squared_error(y_test, y_pred))
print("R² Score:", r2_score(y_test, y_pred))

# ------------------------
# Example: Predict price for a new house
# ------------------------
# Example house: 2000 sq ft, 3 bedrooms, 2 bathrooms
new_house = np.array([[2000, 3, 2]])
predicted_price = model.predict(new_house)
print(f"Predicted Price for 2000 sq ft, 3BHK, 2 Bath: ${predicted_price[0]:,.2f}")
