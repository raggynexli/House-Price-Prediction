import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
data = pd.read_csv("housing.csv")

# Features (Input)
X = data[["Area", "Bedrooms"]]

# Target (Output)
y = data["Price"]

print("Features (X):")
print(X)

print("\nTarget (y):")
print(y)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data:")
print(X_train)

print("\nTesting Data:")
print(X_test)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

print("\nModel trained successfully!")
print(f"Dataset Size: {len(data)} records")

# Predict prices for test data
predictions = model.predict(X_test)

print("\nPrediction Results:")
for actual, predicted in zip(y_test, predictions):
    print(f"Actual: ₹{actual:,.0f} | Predicted: ₹{predicted:,.0f}")

# Evaluate model
mae = mean_absolute_error(y_test, predictions)
r2 = r2_score(y_test, predictions)

print("\nModel Performance:")
print(f"Mean Absolute Error: ₹{mae:,.2f}")
print(f"R² Score: {r2:.4f}")

# Graph: Actual vs Predicted Prices
plt.figure(figsize=(8, 6))

plt.scatter(y_test, predictions)

# Ideal prediction line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")

# Save graph
plt.savefig(
    "graphs/actual_vs_predicted.png"
)

plt.show()

# Predict price for a new house
print("\n--- House Price Prediction ---")

area = float(input("Enter Area of House: "))
bedrooms = int(input("Enter Number of Bedrooms: "))

new_house = pd.DataFrame({
    "Area": [area],
    "Bedrooms": [bedrooms]
})

predicted_price = model.predict(new_house)

print("\nPredicted Price for New House:")
print(f"₹{predicted_price[0]:,.2f}")