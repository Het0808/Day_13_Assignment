import pandas as pd
import numpy as np

# --- Dataset ---

products = {
    "name": [
        "Samsung Galaxy S23", "OnePlus Nord CE", "Apple MacBook Air", "Dell Inspiron 15",
        "Sony WH-1000XM5", "Boat Rockerz 550", "Levi's 511 Jeans", "H&M Slim Fit Shirt",
        "Adidas Running Shoes", "Nike Air Max", "Python Crash Course", "Clean Code",
        "Atomic Habits", "The Pragmatic Programmer", "Instant Pot Duo",
        "Philips Air Fryer", "Ikea KALLAX Shelf", "Milton Water Bottle",
        "Logitech MX Keys", "LG 27 Monitor"
    ],
    "category": [
        "Electronics", "Electronics", "Electronics", "Electronics",
        "Electronics", "Electronics", "Clothing", "Clothing",
        "Clothing", "Clothing", "Books", "Books",
        "Books", "Books", "Home",
        "Home", "Home", "Home",
        "Electronics", "Electronics"
    ],
    "price": [
        74999, 22999, 112999, 58000,
        29990, 1799, 3499, 999,
        6499, 9999, 499, 599,
        399, 649, 8499,
        11999, 7999, 349,
        10999, 27999
    ],
    "stock": [
        120, 230, 45, 89,
        60, 400, 150, 320,
        78, 95, 500, 430,
        610, 290, 55,
        40, 70, 900,
        130, 35
    ],
    "rating": [
        4.3, 4.1, 4.7, 3.9,
        4.6, 3.8, 4.2, 3.7,
        4.4, 4.5, 4.8, 4.9,
        4.7, 4.6, 4.3,
        4.1, 3.6, 4.0,
        4.5, 4.2
    ],
    "num_reviews": [
        3400, 1200, 870, 560,
        2100, 980, 430, 210,
        330, 650, 5200, 3800,
        7100, 2300, 490,
        310, 170, 820,
        1500, 420
    ]
}

df = pd.DataFrame(products)

# --- First 5 Minutes Checklist ---

print("=" * 55)
print("FIRST 5 MINUTES CHECKLIST")
print("=" * 55)

print("\n>> df.shape:", df.shape)
print("\n>> df.dtypes:\n", df.dtypes)
print("\n>> df.head():\n", df.head())
print("\n>> df.info():")
df.info()
print("\n>> df.describe():\n", df.describe())
print("\n>> Null values:\n", df.isnull().sum())

# --- .loc[] operations ---

print("\n" + "=" * 55)
print(".LOC[] OPERATIONS")
print("=" * 55)

# (a) All Electronics
electronics = df.loc[df["category"] == "Electronics"]
print("\n(a) Electronics products:\n", electronics[["name", "price", "rating"]])

# (b) Rated > 4.0 and price < 5000
good_deals = df.loc[(df["rating"] > 4.0) & (df["price"] < 5000)]
print("\n(b) Rating > 4.0 and price < 5000:\n", good_deals[["name", "price", "rating"]])

# (c) Update stock for a specific product
df.loc[df["name"] == "Boat Rockerz 550", "stock"] = 450
print("\n(c) Updated stock for Boat Rockerz 550:", df.loc[df["name"] == "Boat Rockerz 550", "stock"].values[0])

# --- .iloc[] operations ---

print("\n" + "=" * 55)
print(".ILOC[] OPERATIONS")
print("=" * 55)

# (a) First 5 and last 5
print("\n(a) First 5 products:\n", df.iloc[:5][["name", "price"]])
print("\nLast 5 products:\n", df.iloc[-5:][["name", "price"]])

# (b) Every other row
print("\n(b) Every other row:\n", df.iloc[::2][["name", "category"]])

# (c) Rows 10-15 with columns 0-3
print("\n(c) Rows 10-15, columns 0-3:\n", df.iloc[10:16, 0:4])

# --- Filtered DataFrames ---

print("\n" + "=" * 55)
print("FILTERED DATAFRAMES")
print("=" * 55)

budget_products = df[df["price"] < 1000]
premium_products = df[df["price"] > 10000]
popular_products = df[(df["num_reviews"] > 100) & (df["rating"] > 4.0)]

print(f"\nBudget products (< ₹1000): {len(budget_products)} items")
print(f"Premium products (> ₹10000): {len(premium_products)} items")
print(f"Popular products (reviews>100 & rating>4.0): {len(popular_products)} items")

# --- Export to CSV ---

filtered_dfs = {
    "budget_products": budget_products,
    "premium_products": premium_products,
    "popular_products": popular_products
}

for filename, filtered_df in filtered_dfs.items():
    filtered_df.to_csv(f"{filename}.csv", index=False)
    print(f"Exported: {filename}.csv ({len(filtered_df)} rows)")
