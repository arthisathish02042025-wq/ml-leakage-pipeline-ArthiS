import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Re-creating the synthetic dataset from Task 1/2 context
np.random.seed(42)
n_samples = 60
area = np.random.normal(1500, 500, n_samples)
bedrooms = np.random.randint(1, 6, n_samples)
age = np.random.randint(0, 30, n_samples)

# Synthetic price with some random noise
price = (0.05 * area) + (10 * bedrooms) - (0.5 * age) + 5 + np.random.normal(0, 2, n_samples)

X = pd.DataFrame({'area_sqft': area, 'num_bedrooms': bedrooms, 'age_years': age})
model = LinearRegression().fit(X, price)
predictions = model.predict(X)

# Task 3: Compute Residuals
residuals = price - predictions

# Plotting
plt.figure(figsize=(8, 5))
plt.hist(residuals, bins=15, color='skyblue', edgecolor='black')
plt.title('Histogram of Residuals')
plt.xlabel('Residual Value (Price Error)')
plt.ylabel('Frequency')
plt.grid(axis='y', alpha=0.3)
plt.show()

print(f"Mean of residuals: {np.mean(residuals):.4f}")