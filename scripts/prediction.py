import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


# Load cleaned data
df = pd.read_csv(r"C:\Users\bhask\Documents\projects\AI-Enhanced Sales Dashboard with Predictive Insights\output\cleaned_sales.csv")
print(df.head())
print("\nShape:", df.shape)

monthly_sales = df.groupby('Month')['Sales'].sum().reset_index()  # Aggregate monthly sales
print(monthly_sales)

# Prepare features (X) and target (y)
X = monthly_sales[['Month']]
y = monthly_sales['Sales']

print("X (Months):")
print(X)

print("\ny (Sales):")
print(y)

model = LinearRegression()  #Train Linear Regression model
model.fit(X, y)
print("Model trained successfully!")

# Predict next month sales
next_month = [[13]]   # Example: month after December
prediction = model.predict(next_month)

print("Predicted sales for next month:", prediction[0])

# Compare actual vs predicted values
predicted_values = model.predict(X)

comparison = pd.DataFrame({
    'Month': X['Month'],
    'Actual Sales': y,
    'Predicted Sales': predicted_values
})

print(comparison)

#  Plot results
plt.scatter(X, y, label="Actual Sales")
plt.plot(X, predicted_values, label="Predicted Line")

plt.title("Sales Prediction")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.legend()

plt.savefig(r"C:\Users\bhask\Documents\projects\AI-Enhanced Sales Dashboard with Predictive Insights\images\prediction_plot.png")
plt.show()

print("Graph saved as prediction_plot.png")

print("\n Prediction completed successfully!")


result = pd.DataFrame({
    "Metric": ["Predicted Sales (Next Month)"],
    "Value": [prediction[0]]
})

result.to_csv(r"C:\Users\bhask\Documents\projects\AI-Enhanced Sales Dashboard with Predictive Insights\output\prediction.csv", index=False)

print("\nPrediction saved to prediction.csv")