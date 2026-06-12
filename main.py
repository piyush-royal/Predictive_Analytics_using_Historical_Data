import pandas as pd
import matplotlib.pyplot as plt

# Load datasets
train = pd.read_csv("train.csv")
stores = pd.read_csv("stores.csv")
features = pd.read_csv("features.csv")

print("Train Shape:", train.shape)
print("Stores Shape:", stores.shape)
print("Features Shape:", features.shape)

print("\nTrain Dataset:")
print(train.head())
print("\nTrain Info:")
print(train.info())

print("\nMissing Values:")
print(train.isnull().sum())

print("\nSummary Statistics:")
print(train.describe())
# Merge datasets
df = train.merge(stores, on="Store", how="left")
df = df.merge(features, on=["Store", "Date"], how="left")

print("\nMerged Dataset Shape:")
print(df.shape)

print(df.head())


# Convert Date column
df["Date"] = pd.to_datetime(df["Date"])

# Total weekly sales by date
sales_trend = df.groupby("Date")["Weekly_Sales"].sum()

plt.figure(figsize=(12,6))
plt.plot(sales_trend.index, sales_trend.values)
plt.title("Walmart Weekly Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.grid(True)

plt.savefig("sales_trend.png")
plt.show()
holiday_sales = df.groupby("IsHoliday_x")["Weekly_Sales"].mean()

plt.figure(figsize=(6,4))
holiday_sales.plot(kind="bar")
plt.title("Average Sales: Holiday vs Non-Holiday")
plt.ylabel("Average Weekly Sales")
plt.xticks(rotation=0)
plt.show()
top_stores = df.groupby("Store")["Weekly_Sales"].sum().sort_values(ascending=False).head(10)

import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))
top_stores.plot(kind="bar")
plt.title("Top 10 Stores by Total Sales")
plt.xlabel("Store")
plt.ylabel("Total Sales")
plt.grid(axis="y")

plt.savefig("top10_stores.png")
plt.show()
df["Date"] = pd.to_datetime(df["Date"])

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Week"] = df["Date"].dt.isocalendar().week.astype(int)
df.fillna(0, inplace=True)
features = [
    "Store",
    "Dept",
    "Temperature",
    "Fuel_Price",
    "CPI",
    "Unemployment",
    "Year",
    "Month",
    "Week"
]

X = df[features]
y = df["Weekly_Sales"]
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

mae = mean_absolute_error(y_test, rf_pred)
rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
r2 = r2_score(y_test, rf_pred)

print("\nRandom Forest Results")
print("MAE :", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)
import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))

plt.plot(y_test.values[:100], label="Actual")
plt.plot(rf_pred[:100], label="RF Predicted")

plt.title("Random Forest: Actual vs Predicted Sales")
plt.xlabel("Samples")
plt.ylabel("Weekly Sales")
plt.legend()

plt.show()