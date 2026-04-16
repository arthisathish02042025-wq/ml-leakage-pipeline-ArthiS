import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression

# 1. Create Synthetic Dataset
np.random.seed(42)
n = 60
area = np.random.normal(1500, 500, n).clip(500, 4000)
bedrooms = np.random.randint(1, 6, n)
age = np.random.randint(0, 30, n)

# Formula: price = (area * 0.05) + (bedrooms * 10) - (age * 0.5) + noise
price = (area * 0.05) + (bedrooms * 10) - (age * 0.5) + np.random.normal(0, 5, n)

df = pd.DataFrame({
    'area_sqft': area,
    'num_bedrooms': bedrooms,
    'age_years': age,
    'price_lakhs': price
})

# 2. Build Model
X = df[['area_sqft', 'num_bedrooms', 'age_years']]
y = df['price_lakhs']

model = LinearRegression()
model.fit(X, y)

# 3. Results
print(f"Intercept: {model.intercept_:.4f}")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature} Coefficient: {coef:.4f}")

df['predicted_price'] = model.predict(X)
print("\nFirst Five Actual vs. Predicted Prices:")
print(df[['price_lakhs', 'predicted_price']].head())