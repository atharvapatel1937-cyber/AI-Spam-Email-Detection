import pandas as pd

# Load the dataset
file_path = "dataset/spam.csv"
df = pd.read_csv(file_path, encoding="latin-1")

# 1. Number of rows and columns
print("=== Shape of Dataset (Rows, Columns) ===")
print(df.shape)

# 2. Column names
print("\n=== Column Names ===")
print(list(df.columns))

# 3. First 5 rows of data
print("\n=== First 5 Rows ===")
print(df.head())

# 4. Count of each class (ham vs spam)
print("\n=== Label Distribution ===")
print(df["v1"].value_counts())

# 5. Check for null/missing values
print("\n=== Missing Values ===")
print(df.isnull().sum())
