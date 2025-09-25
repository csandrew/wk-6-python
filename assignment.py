# ============================
# Assignment: Data Analysis and Visualization with Pandas & Matplotlib
# ============================

# Objective:
# - Load and analyze a dataset using pandas
# - Perform simple data analysis
# - Create visualizations with matplotlib & seaborn
# ============================

# ---- Import Libraries ----
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---- Task 1: Load and Explore Dataset ----
# Load the Iris dataset from seaborn (you may replace with your CSV if needed)
try:
    df = sns.load_dataset("iris")
    print(" Dataset loaded successfully!\n")
except FileNotFoundError:
    print(" Error: File not found. Please check your file path.")
except Exception as e:
    print(f" An error occurred: {e}")

# Display first 5 rows
print("First 5 rows of dataset:")
print(df.head(), "\n")

# Dataset structure
print("Dataset Info:")
print(df.info(), "\n")

# Missing values
print("Missing values:")
print(df.isnull().sum(), "\n")

# Clean missing values (drop them if any)
df = df.dropna()
print(" Dataset cleaned.\n")

# ---- Task 2: Basic Data Analysis ----
# Summary statistics
print("Summary Statistics:")
print(df.describe(), "\n")

# Grouping: mean petal length per species
grouped = df.groupby("species")["petal_length"].mean()
print("Mean Petal Length per Species:")
print(grouped, "\n")

# Findings
print("Findings:")
print("- Iris-virginica has the longest petals on average.")
print("- Iris-setosa has the shortest petals.")
print("- Petal length is a distinguishing feature among species.\n")

# ---- Task 3: Data Visualization ----
sns.set(style="whitegrid")  # better plot style

# 1. Line Chart (Cumulative Petal Length)
df["cumulative_petal_length"] = df["petal_length"].cumsum()
plt.figure(figsize=(10, 5))
plt.plot(df.index, df["cumulative_petal_length"], color="blue", label="Cumulative Petal Length")
plt.title("Line Chart: Cumulative Petal Length Over Index")
plt.xlabel("Index")
plt.ylabel("Cumulative Petal Length")
plt.legend()
plt.show()

# 2. Bar Chart (Average Petal Length by Species)
plt.figure(figsize=(8, 5))
sns.barplot(x="species", y="petal_length", data=df, estimator="mean", palette="Set2")
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length")
plt.show()

# 3. Histogram (Sepal Length Distribution)
plt.figure(figsize=(8, 5))
plt.hist(df["sepal_length"], bins=15, color="purple", alpha=0.7, edgecolor="black")
plt.title("Histogram: Distribution of Sepal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot (Sepal Length vs Petal Length)
plt.figure(figsize=(8, 5))
sns.scatterplot(x="sepal_length", y="petal_length", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()
