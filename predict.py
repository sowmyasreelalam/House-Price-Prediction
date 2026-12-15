
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained model

model = joblib.load("house_price_model.pkl")

# Get new house details

area = 1500
bedrooms = 3
age = 4

# Create input DataFrame

new_house = pd.DataFrame({
    "Area": [area],
    "Bedrooms": [bedrooms],
    "Age": [age]
})

# Predict price

predicted_price = model.predict(new_house)

print("Predicted House Price:", predicted_price[0])

print("Price in Lakhs:", predicted_price[0] / 100000)

# Plot predicted price across a range of house areas

areas = range(1000, 3001, 100)
price_inputs = pd.DataFrame({
    "Area": areas,
    "Bedrooms": [bedrooms] * len(areas),
    "Age": [age] * len(areas)
})
prices_in_lakhs = model.predict(price_inputs) / 100000

plt.figure(figsize=(10, 6))
plt.plot(areas, prices_in_lakhs, marker="o", linewidth=2)
plt.scatter(area, predicted_price[0] / 100000, color="red", zorder=3)
plt.annotate(
    f"{predicted_price[0] / 100000:.2f} lakhs",
    (area, predicted_price[0] / 100000),
    textcoords="offset points",
    xytext=(10, 10)
)
plt.title("Predicted House Price vs Area")
plt.xlabel("Area (sq ft)")
plt.ylabel("Predicted Price (lakhs)")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
