from collections import Counter
from itertools import combinations
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Set visualization style
sns.set_theme(style="whitegrid")

# 1. Load the Dataset
# Replace 'sales_data.csv' with your actual dataset file path
df = pd.read_csv("Sales Data.csv")

# Display initial overview of the dataset
print("Dataset Shape:", df.shape)
print(df.head())
print(df.info())

# 2. Data Cleaning
# Drop rows with all missing values
df = df.dropna(how="all")

# Remove header rows if repeated inside the dataset
df = df[df["Order Date"] != "Order Date"]

# Convert data types correctly
df["Quantity Ordered"] = pd.to_numeric(df["Quantity Ordered"])
df["Price Each"] = pd.to_numeric(df["Price Each"])
df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")

# Drop rows where dates failed parsing
df = df.dropna(subset=["Order Date"])

# Recalculate/Ensure Sales column is correct
df["Sales"] = df["Quantity Ordered"] * df["Price Each"]

# Extract extra temporal features if needed
df["Month"] = df["Order Date"].dt.month
df["Hour"] = df["Order Date"].dt.hour


# 3. EDA & Visualizations

# --- Question 1: What was the best month for sales? ---
sales_by_month = df.groupby("Month")["Sales"].sum().reset_index()

plt.figure(figsize=(10, 5))
sns.barplot(
    x="Month", y="Sales", data=sales_by_month, palette="viridis", hue="Month"
)
plt.title("Total Sales Revenue by Month", fontsize=14, fontweight="bold")
plt.xlabel("Month", fontsize=12)
plt.ylabel("Sales in USD ($)", fontsize=12)
plt.xticks(
    ticks=range(12),
    labels=[
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ],
)
plt.show()

# --- Question 2: Which city generated the highest sales? ---
sales_by_city = df.groupby("City")["Sales"].sum().reset_index()

plt.figure(figsize=(12, 6))
sns.barplot(
    x="Sales",
    y="City",
    data=sales_by_city.sort_values(by="Sales", ascending=False),
    palette="magma",
    hue="City",
)
plt.title("Total Sales Revenue by City", fontsize=14, fontweight="bold")
plt.xlabel("Sales in USD ($)", fontsize=12)
plt.ylabel("City", fontsize=12)
plt.show()

# --- Question 3: What time of day should we display advertisements? ---
sales_by_hour = df.groupby("Hour")["Sales"].count().reset_index()

plt.figure(figsize=(12, 5))
plt.plot(
    sales_by_hour["Hour"],
    sales_by_hour["Sales"],
    marker="o",
    color="b",
    linewidth=2,
)
plt.xticks(range(0, 24))
plt.title("Order Count by Hour of the Day", fontsize=14, fontweight="bold")
plt.xlabel("Hour (24-Hour Format)", fontsize=12)
plt.ylabel("Number of Orders", fontsize=12)
plt.grid(True)
plt.show()

# --- Question 4: What products are most often sold together? ---
df_dup = df[df["Order ID"].duplicated(keep=False)]
df_dup["Grouped"] = df_dup.groupby("Order ID")["Product"].transform(
    lambda x: ",".join(x)
)
df_dup = df_dup[["Order ID", "Grouped"]].drop_duplicates()

count = Counter()
for row in df_dup["Grouped"]:
  row_list = row.split(",")
  count.update(combinations(row_list, 2))

print("\n--- Top 5 Pairs of Products Sold Together ---")
for key, value in count.most_common(5):
  print(f"{key[0]} + {key[1]}: {value} times")

# --- Question 5: What product sold the most quantity? ---
product_sales = df.groupby("Product")["Quantity Ordered"].sum().reset_index()

plt.figure(figsize=(14, 6))
sns.barplot(
    x="Product",
    y="Quantity Ordered",
    data=product_sales.sort_values(by="Quantity Ordered", ascending=False),
    palette="coolwarm",
    hue="Product",
)
plt.xticks(rotation=90)
plt.title("Total Quantity Sold by Product", fontsize=14, fontweight="bold")
plt.xlabel("Product", fontsize=12)
plt.ylabel("Quantity Ordered", fontsize=12)
plt.show()

# --- Question 6: Are weekend shoppers buying at different times compared to weekday shoppers? ---
# Extract Day of the Week (0 = Monday, 6 = Sunday)
df['Day_Name'] = df['Order Date'].dt.day_name()

# Create pivot table for heatmap
pivot_table = df.pivot_table(index='Day_Name', columns='Hour', values='Order ID', aggfunc='count')

plt.figure(figsize=(12, 6))
sns.heatmap(pivot_table, cmap="Blues", linewidths=.5)
plt.title("Order Volume Heatmap by Day and Hour", fontsize=14, fontweight="bold")
plt.show()

# --- Question 7: Do cheaper items naturally sell in much higher quantities, or do premium items drive steady volume? ---
product_summary = df.groupby('Product').agg({'Price Each': 'mean', 'Quantity Ordered': 'sum'}).reset_index()

plt.figure(figsize=(10, 6))
sns.regplot(x='Price Each', y='Quantity Ordered', data=product_summary, color='purple', scatter_kws={'s': 100})
plt.title("Price vs. Total Quantity Sold", fontsize=14, fontweight="bold")
plt.xlabel("Price Each ($)")
plt.ylabel("Total Quantity Sold")
plt.show()

