from collections import Counter
from itertools import combinations
import pandas as pd
import plotly.express as px
import streamlit as st

# 1. Page Configuration
st.set_page_config(
    page_title="Retail Sales Dashboard", page_icon="📊", layout="wide"
)
st.title("📊 Retail Sales Exploratory Dashboard")
st.markdown(
    "Interactive analysis of retail transactions, city performance, peak"
    " hours, and product bundles."
)


# 2. Load & Clean Data (Cached for fast performance)
@st.cache_data
def load_data():
  # Supports both CSV and Excel
  try:
    df = pd.read_csv("Sales Data.csv")
  except FileNotFoundError:
    df = pd.read_excel("Sales Data.xlsx")

  df = df.dropna(how="all")
  df = df[df["Order Date"] != "Order Date"]

  df["Quantity Ordered"] = pd.to_numeric(df["Quantity Ordered"])
  df["Price Each"] = pd.to_numeric(df["Price Each"])
  df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
  df = df.dropna(subset=["Order Date"])

  df["Sales"] = df["Quantity Ordered"] * df["Price Each"]
  df["Month"] = df["Order Date"].dt.month
  df["Month_Name"] = df["Order Date"].dt.strftime("%b")
  df["Hour"] = df["Order Date"].dt.hour
  df["Day_Name"] = df["Order Date"].dt.day_name()
  return df


df = load_data()

# 3. Sidebar Filters
st.sidebar.header("Filter Data")
selected_cities = st.sidebar.multiselect(
    "Select Cities",
    options=sorted(df["City"].unique()),
    default=sorted(df["City"].unique()),
)

selected_months = st.sidebar.multiselect(
    "Select Months",
    options=sorted(df["Month"].unique()),
    default=sorted(df["Month"].unique()),
)

filtered_df = df[
    (df["City"].isin(selected_cities)) & (df["Month"].isin(selected_months))
]

if filtered_df.empty:
  st.warning(
      "No data available for the selected filters. Please adjust your sidebar"
      " selections."
  )
  st.stop()

# 4. Top KPI Metrics Row
total_revenue = filtered_df["Sales"].sum()
total_orders = filtered_df["Order ID"].nunique()
total_units = int(filtered_df["Quantity Ordered"].sum())
avg_order_value = total_revenue / total_orders if total_orders > 0 else 0

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Revenue", f"${total_revenue:,.2f}")
col2.metric("Total Orders", f"{total_orders:,}")
col3.metric("Units Sold", f"{total_units:,}")
col4.metric("Avg Order Value", f"${avg_order_value:,.2f}")

st.divider()

# 5. Row 1: Monthly Sales & City Sales
row1_col1, row1_col2 = st.columns(2)

with row1_col1:
  st.subheader("1. Total Sales Revenue by Month")
  sales_by_month = (
      filtered_df.groupby(["Month", "Month_Name"])["Sales"].sum().reset_index()
  )
  fig_month = px.bar(
      sales_by_month,
      x="Month_Name",
      y="Sales",
      color="Sales",
      color_continuous_scale="Viridis",
      labels={"Month_Name": "Month", "Sales": "Sales ($)"},
  )
  st.plotly_chart(fig_month, use_container_width=True)

with row1_col2:
  st.subheader("2. Total Sales Revenue by City")
  sales_by_city = (
      filtered_df.groupby("City")["Sales"]
      .sum()
      .sort_values(ascending=True)
      .reset_index()
  )
  fig_city = px.bar(
      sales_by_city,
      x="Sales",
      y="City",
      orientation="h",
      color="Sales",
      color_continuous_scale="Magma",
      labels={"Sales": "Sales ($)", "City": "City"},
  )
  st.plotly_chart(fig_city, use_container_width=True)

# 6. Row 2: Hourly Order Trend & Day/Hour Heatmap
row2_col1, row2_col2 = st.columns(2)

with row2_col1:
  st.subheader("3. Order Count by Hour of the Day")
  sales_by_hour = filtered_df.groupby("Hour")["Order ID"].count().reset_index()
  fig_hour = px.line(
      sales_by_hour,
      x="Hour",
      y="Order ID",
      markers=True,
      labels={"Hour": "Hour (24-Hour Format)", "Order ID": "Number of Orders"},
  )
  fig_hour.update_xaxes(tickmode="linear", dtick=2)
  st.plotly_chart(fig_hour, use_container_width=True)

with row2_col2:
  st.subheader("4. Order Volume Heatmap (Day vs. Hour)")
  day_order = [
      "Monday",
      "Tuesday",
      "Wednesday",
      "Thursday",
      "Friday",
      "Saturday",
      "Sunday",
  ]
  pivot_table = filtered_df.pivot_table(
      index="Day_Name", columns="Hour", values="Order ID", aggfunc="count"
  ).reindex(day_order)
  fig_heatmap = px.imshow(
      pivot_table,
      labels=dict(x="Hour of Day", y="Day of Week", color="Orders"),
      color_continuous_scale="Blues",
      aspect="auto",
  )
  st.plotly_chart(fig_heatmap, use_container_width=True)

# 7. Row 3: Top Products & Price vs Quantity
row3_col1, row3_col2 = st.columns(2)

with row3_col1:
  st.subheader("5. Total Quantity Sold by Product")
  product_sales = (
      filtered_df.groupby("Product")["Quantity Ordered"]
      .sum()
      .sort_values(ascending=False)
      .reset_index()
  )
  fig_prod = px.bar(
      product_sales,
      x="Product",
      y="Quantity Ordered",
      color="Quantity Ordered",
      color_continuous_scale="Teal",
  )
  fig_prod.update_xaxes(tickangle=45)
  st.plotly_chart(fig_prod, use_container_width=True)

with row3_col2:
  st.subheader("6. Price vs. Total Quantity Sold")
  product_summary = (
      filtered_df.groupby("Product")
      .agg({"Price Each": "mean", "Quantity Ordered": "sum"})
      .reset_index()
  )
  fig_scatter = px.scatter(
      product_summary,
      x="Price Each",
      y="Quantity Ordered",
      hover_name="Product",
      size="Quantity Ordered",
      color="Price Each",
      labels={"Price Each": "Price Each ($)", "Quantity Ordered": "Total Sold"},
  )
  st.plotly_chart(fig_scatter, use_container_width=True)

# 8. Row 4: Market Basket Analysis (Products Sold Together)
st.subheader("7. Top 10 Product Pairs Frequently Sold Together")
df_dup = filtered_df[filtered_df["Order ID"].duplicated(keep=False)].copy()
df_dup["Grouped"] = df_dup.groupby("Order ID")["Product"].transform(
    lambda x: ",".join(x)
)
df_dup = df_dup[["Order ID", "Grouped"]].drop_duplicates()

count = Counter()
for row in df_dup["Grouped"]:
  row_list = row.split(",")
  count.update(combinations(row_list, 2))

if count:
  pairs_df = pd.DataFrame(
      [
          {"Product 1": k[0], "Product 2": k[1], "Times Bought Together": v}
          for k, v in count.most_common(10)
      ]
  )
  st.dataframe(pairs_df, use_container_width=True, hide_index=True)
else:
  st.info("Not enough multi-item orders in the current filter selection.")