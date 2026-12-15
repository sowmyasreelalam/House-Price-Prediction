
# Step 1: Import libraries

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

import joblib

# Step 2: Load dataset

data = pd.read_csv("dataset/house_data.csv")

print("Dataset:")
print(data.head())

# Step 3: Separate features and target

X = data[["Area", "Bedrooms", "Age"]]

y = data["Price"]

# Step 4: Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Create model

model = LinearRegression()

# Step 6: Train model

model.fit(X_train, y_train)

# Step 7: Make predictions

predictions = model.predict(X_test)

# Step 8: Evaluate model

mae = mean_absolute_error(y_test, predictions)

mse = mean_squared_error(y_test, predictions)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, predictions)

print("\nModel Evaluation")

print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)

# Step 9: Save trained model

joblib.dump(model, "house_price_model.pkl")

print("\nModel saved successfully!")
