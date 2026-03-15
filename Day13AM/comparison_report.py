import pandas as pd
import numpy as np

# --- 3 months of sales data ---

jan_sales = pd.DataFrame({
    "product": ["Laptop", "Headphones", "Keyboard", "Mouse", "Monitor"],
    "units_sold": [30, 85, 120, 200, 45],
    "unit_price": [55000, 2500, 1800, 800, 18000],
    "category": ["Electronics", "Electronics", "Accessories", "Accessories", "Electronics"]
})

feb_sales = pd.DataFrame({
    "product": ["Laptop", "Headphones", "Keyboard", "Mouse", "Monitor"],
    "units_sold": [40, 70, 100, 180, 60],
    "unit_price": [55000, 2500, 1800, 800, 18000],
    "category": ["Electronics", "Electronics", "Accessories", "Accessories", "Electronics"]
})

mar_sales = pd.DataFrame({
    "product": ["Laptop", "Headphones", "Keyboard", "Mouse", "Monitor"],
    "units_sold": [55, 110, 145, 260, 75],
    "unit_price": [55000, 2500, 1800, 800, 18000],
    "category": ["Electronics", "Electronics", "Accessories", "Accessories", "Electronics"]
})

# Revenue column
for df in [jan_sales, feb_sales, mar_sales]:
    df["revenue"] = df["units_sold"] * df["unit_price"]

# --- Per-month metrics ---

def get_monthly_stats(df):
    total_revenue = df["revenue"].sum()
    avg_order_value = df["revenue"].mean()
    top_product = df.loc[df["revenue"].idxmax(), "product"]
    return total_revenue, avg_order_value, top_product

jan_stats = get_monthly_stats(jan_sales)
feb_stats = get_monthly_stats(feb_sales)
mar_stats = get_monthly_stats(mar_sales)

# --- Summary comparison DataFrame ---

summary_df = pd.DataFrame({
    "total_revenue": [jan_stats[0], feb_stats[0], mar_stats[0]],
    "avg_order_value": [jan_stats[1], feb_stats[1], mar_stats[1]],
    "top_product": [jan_stats[2], feb_stats[2], mar_stats[2]]
}, index=["January", "February", "March"])

print("=" * 55)
print("MONTHLY SALES COMPARISON")
print("=" * 55)
print(summary_df)

# --- df.query() for filtering ---

print("\n>> Electronics only (Jan) using .query():")
print(jan_sales.query("category == 'Electronics'")[["product", "revenue"]])

print("\n>> High revenue products (Mar) - revenue > 500000 using .query():")
print(mar_sales.query("revenue > 500000")[["product", "units_sold", "revenue"]])

# --- nlargest and nsmallest ---

all_sales = pd.concat([jan_sales, feb_sales, mar_sales], ignore_index=True)

print("\n>> Top 3 revenue generating records across all months:")
print(all_sales.nlargest(3, "revenue")[["product", "units_sold", "revenue"]])

print("\n>> Bottom 3 revenue generating records across all months:")
print(all_sales.nsmallest(3, "revenue")[["product", "units_sold", "revenue"]])
