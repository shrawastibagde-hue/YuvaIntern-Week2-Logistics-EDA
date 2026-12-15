
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Create graphs folder
os.makedirs("graphs", exist_ok=True)

print("All libraries imported successfully!")

# STEP 1: Load Dataset
df = pd.read_csv("data/olist_orders_dataset.csv")

print("\nDataset loaded successfully!")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

# STEP 2: Check Missing Values
print("\nMissing Values in Each Column:")
print(df.isnull().sum())

# STEP 3: Check Duplicate Rows
print("\nTotal Duplicate Rows:")
print(df.duplicated().sum())

# STEP 4: Check Order Status
print("\nOrder Status Count:")
print(df["order_status"].value_counts())

# STEP 5: Convert Date Columns
date_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

for col in date_columns:
    df[col] = pd.to_datetime(df[col], errors="coerce")

print("\nDate Columns Converted Successfully!")

print("\nUpdated Dataset Information:")
df.info()

# STEP 6: Calculate Delivery Time
df["delivery_time_days"] = (
    df["order_delivered_customer_date"] -
    df["order_purchase_timestamp"]
).dt.days

print("\nDelivery Time Analysis:")
print(df["delivery_time_days"].describe())

# STEP 7: Calculate Delivery Delay
df["delivery_delay_days"] = (
    df["order_delivered_customer_date"] -
    df["order_estimated_delivery_date"]
).dt.days

print("\nDelivery Delay Analysis:")
print(df["delivery_delay_days"].describe())

# STEP 8: Count Delivery Performance
print("\nOrders Delivered Late:")
print((df["delivery_delay_days"] > 0).sum())

print("\nOrders Delivered Early:")
print((df["delivery_delay_days"] < 0).sum())

print("\nOrders Delivered On Time:")
print((df["delivery_delay_days"] == 0).sum())

# STEP 9: Delivery Time Distribution
plt.figure(figsize=(10, 5))
sns.histplot(
    df["delivery_time_days"].dropna(),
    bins=30,
    kde=True
)
plt.title("Distribution of Order Delivery Time")
plt.xlabel("Delivery Time (Days)")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig("graphs/delivery_time_distribution.png")
plt.show()

# STEP 10: Delivery Time Box Plot
plt.figure(figsize=(10, 5))
sns.boxplot(x=df["delivery_time_days"])
plt.title("Box Plot of Order Delivery Time")
plt.xlabel("Delivery Time (Days)")
plt.tight_layout()
plt.savefig("graphs/delivery_time_boxplot.png")
plt.show()

# STEP 11: Purchase Date vs Delivery Time
plt.figure(figsize=(12, 5))

delivered_df = df.dropna(
    subset=["order_purchase_timestamp", "delivery_time_days"]
)

plt.scatter(
    delivered_df["order_purchase_timestamp"],
    delivered_df["delivery_time_days"],
    alpha=0.3
)

plt.title("Purchase Date vs Delivery Time")
plt.xlabel("Order Purchase Date")
plt.ylabel("Delivery Time (Days)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/purchase_date_vs_delivery_time.png")
plt.show()

# STEP 12: Order Status Distribution
plt.figure(figsize=(10, 5))

sns.countplot(
    data=df,
    x="order_status",
    order=df["order_status"].value_counts().index
)

plt.title("Distribution of Order Status")
plt.xlabel("Order Status")
plt.ylabel("Number of Orders")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("graphs/order_status_distribution.png")
plt.show()

# STEP 13: Monthly Order Trend
df["purchase_month"] = (
    df["order_purchase_timestamp"].dt.to_period("M")
)

monthly_orders = df.groupby("purchase_month")["order_id"].count()

plt.figure(figsize=(12, 5))
monthly_orders.plot(kind="line", marker="o")
plt.title("Monthly Order Trend")
plt.xlabel("Month")
plt.ylabel("Number of Orders")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("graphs/monthly_order_trend.png")
plt.show()

# STEP 14: Monthly Average Delivery Time
monthly_delivery = df.groupby("purchase_month")[
    "delivery_time_days"
].mean()

plt.figure(figsize=(12, 5))
monthly_delivery.plot(kind="line", marker="o")
plt.title("Monthly Average Delivery Time")
plt.xlabel("Month")
plt.ylabel("Average Delivery Time (Days)")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("graphs/monthly_average_delivery_time.png")
plt.show()

# STEP 15: Delivery Delay Distribution
plt.figure(figsize=(10, 5))

sns.histplot(
    df["delivery_delay_days"].dropna(),
    bins=30,
    kde=True
)

plt.title("Distribution of Delivery Delay")
plt.xlabel("Delivery Delay (Days)")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig("graphs/delivery_delay_distribution.png")
plt.show()

# STEP 16: Delivery Performance
late = (df["delivery_delay_days"] > 0).sum()
early = (df["delivery_delay_days"] < 0).sum()
on_time = (df["delivery_delay_days"] == 0).sum()

performance = pd.Series({
    "Late": late,
    "Early": early,
    "On Time": on_time
})

plt.figure(figsize=(8, 5))
performance.plot(kind="bar")
plt.title("Delivery Performance")
plt.xlabel("Delivery Category")
plt.ylabel("Number of Orders")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("graphs/delivery_performance.png")
plt.show()

print("\nDelivery Performance Summary:")
print(performance)

# STEP 17: Monthly Late Delivery Trend
late_orders = df[df["delivery_delay_days"] > 0]

monthly_late = late_orders.groupby("purchase_month")[
    "order_id"
].count()

plt.figure(figsize=(12, 5))
monthly_late.plot(kind="line", marker="o")
plt.title("Monthly Late Delivery Trend")
plt.xlabel("Month")
plt.ylabel("Number of Late Orders")
plt.xticks(rotation=45)
plt.grid(True)
plt.tight_layout()
plt.savefig("graphs/monthly_late_delivery_trend.png")
plt.show()

# STEP 18: Final EDA Summary
summary = {
    "Total Orders": len(df),
    "Delivered Orders": (df["order_status"] == "delivered").sum(),
    "Valid Delivery Time / Delay Records": df["delivery_delay_days"].notna().sum(),
    "Average Delivery Time": df["delivery_time_days"].mean(),
    "Median Delivery Time": df["delivery_time_days"].median(),
    "Late Deliveries": late,
    "Early Deliveries": early,
    "On Time Deliveries": on_time,
    "Duplicate Rows": df.duplicated().sum()
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Metric", "Value"]
)

print("\nFinal EDA Summary:")
print(summary_df)

# STEP 19: Save Summary CSV
summary_df.to_csv("graphs/eda_summary.csv", index=False)

print("\nEDA Summary Saved Successfully!")

print("\nAll EDA Steps Completed Successfully!")
