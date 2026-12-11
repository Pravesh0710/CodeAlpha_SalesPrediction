import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load dataset
df = pd.read_csv("dataset.csv")

# Remove unnecessary index column
df = df.drop(columns=["Unnamed: 0"])

# 1. Display first 5 rows
print("First 5 rows:")
print(df.head())

# 2. Dataset dimensions
print("\nDataset Shape:")
print(df.shape)

# 3. Dataset information
print("\nDataset Information:")
print(df.info())

# 4. Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# 5. Statistical summary
print("\nStatistical Summary:")
print(df.describe())


# Set visualization style
sns.set_theme(style="whitegrid")

# 1. Correlation Heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(
    df.corr(),
    annot=True,
    cmap="Greens",
    fmt=".2f"
)

plt.title("Correlation Between Advertising and Sales")
plt.tight_layout()
sns.regplot(data=df, x="TV", y="Sales")
sns.regplot(data=df, x="Radio", y="Sales")
sns.regplot(data=df, x="Newspaper", y="Sales")



# Feature Selection

# Independent variables (Input)
X = df[['TV', 'Radio', 'Newspaper']]

# Dependent variable (Output)
y = df['Sales']

# Check dimensions
print("Input Features Shape:", X.shape)
print("Target Variable Shape:", y.shape)

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

#Train test split 
X_train, X_test, y_train, y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print("Training Input:", X_train.shape)
print("Testing Input:", X_test.shape)


model = LinearRegression()

# Train model using training data
model.fit(X_train, y_train)

# Display model parameters
print("Intercept:", model.intercept_)
print("Coefficients:", model.coef_)


# Make Predictions

y_pred = model.predict(X_test)

# Display actual and predicted sales
print("\nActual vs Predicted Sales")

comparison = pd.DataFrame({
    'Actual Sales': y_test.values,
    'Predicted Sales': y_pred
})

print(comparison.head(10))


# Model Evaluation

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance")
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# Actual vs Predicted Visualization

plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_pred, alpha=0.7)
# Perfect prediction reference line
plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    'r--'
)

plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")

plt.title("Actual vs Predicted Sales")

plt.tight_layout()
plt.show()

# Save trained model
with open("sales_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully!")
