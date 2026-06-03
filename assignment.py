import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes

print("="*50)
print("SECTION 1: EduAnalytics (NumPy Mathematical Engine)")
print("="*50)

# Dataset Context
time_studied = np.array([1, 2, 4, 5, 2])
cgpa = np.array([2.1, 3.4, 2.8, 4.5, 3.9])

# ---------------------------------------------------------
# Task 1: System of Linear Equations (Ax = B)
# ---------------------------------------------------------
# Slicing first two data points
x_sliced = time_studied[:2]  # [1, 2]
y_sliced = cgpa[:2]          # [2.1, 3.4]

# Setting up Ax = B. Equation: w1(x) + w2(1) = y
A = np.vstack([x_sliced, np.ones(len(x_sliced))]).T
B = y_sliced

# Solving for w1 (x_coeff) and w2 (y_coeff)
coefficients = np.linalg.solve(A, B)
w1, w2 = coefficients

print("\n--- Task 1: Linear Equations ---")
print(f"Calculated Coefficients -> w1 (slope): {w1:.2f}, w2 (intercept): {w2:.2f}")

# ---------------------------------------------------------
# Task 2: Logistic Regression (Numpy Vectorization)
# ---------------------------------------------------------
# Linear combination: z = w1*x + w2
z = (w1 * time_studied) + w2

# Sigmoid Activation
probabilities = 1 / (1 + np.exp(-z))

# Applying threshold (0.5)
predictions = np.where(probabilities >= 0.5, "Pass", "Fail")

print("\n--- Task 2: Logistic Regression ---")
print(f"Probabilities: {probabilities.round(3)}")
print(f"Final Predictions: {predictions}")

# ---------------------------------------------------------
# Task 3: Linear Regression (y = a + bX)
# ---------------------------------------------------------
# Calculating slope (b) and intercept (a) for the entire dataset
mean_x = np.mean(time_studied)
mean_y = np.mean(cgpa)

# b = Covariance(x,y) / Variance(x)
b = np.sum((time_studied - mean_x) * (cgpa - mean_y)) / np.sum((time_studied - mean_x)**2)
a = mean_y - (b * mean_x)

# Linear combinations across entire data
y_pred = a + (b * time_studied)

print("\n--- Task 3: Linear Regression ---")
print(f"Regression Model: y = {a:.2f} + {b:.2f}(X)")
print(f"Predicted CGPAs: {y_pred.round(2)}")


print("\n" + "="*50)
print("SECTION 2: DiaTech Imaging & Pandas Workflow")
print("="*50)

# ---------------------------------------------------------
# Task 4: Image Representation in NumPy
# ---------------------------------------------------------
# 1. Binary Image (1 channel, 0 or 1)
binary_img = np.random.randint(0, 2, size=(4, 4))

# 2. Grayscale Image (1 channel, 0-255)
gray_img = np.random.randint(0, 256, size=(4, 4))

# 3. RGB Image (3 channels, 0-255)
rgb_img = np.random.randint(0, 256, size=(4, 4, 3))

# Image Modification Filter: Cleaning pixel noise (Setting center slice to 0)
cleaned_gray_img = gray_img.copy()
cleaned_gray_img[1:3, 1:3] = 0

print("\n--- Task 4: NumPy Image Filter ---")
print("Original Grayscale Image:\n", gray_img)
print("Modified Grayscale Image (Center zeroed):\n", cleaned_gray_img)

# ---------------------------------------------------------
# Task 5: Pandas Workflow (Heart Disease Dataset)
# ---------------------------------------------------------
# Mock dataset for the medical logs
heart_data = pd.DataFrame({
    'Patient_ID': [101, 102, 103, 104, 105],
    'Age': [45, 62, 55, 70, 48],
    'Cholesterol': [210, 280, 240, 310, 220],
    'Risk_Status': ['Low', 'High', 'Medium', 'High', 'Low']
})

# Isolate high-risk records (.loc)
high_risk = heart_data.loc[heart_data['Risk_Status'] == 'High']

# Extract targeted sample slice (.iloc) - First 3 rows, first 3 columns
sample_slice = heart_data.iloc[0:3, 0:3]

# Apply aggregation (.groupby)
trend_analysis = heart_data.groupby('Risk_Status')['Cholesterol'].mean().reset_index()

print("\n--- Task 5: Pandas Aggregation ---")
print("Average Cholesterol by Risk Status:\n", trend_analysis)


print("\n" + "="*50)
print("SECTION 3: AuraHealth Corp (EDA & Matplotlib)")
print("="*50)

# ---------------------------------------------------------
# Task 6: Exploratory Data Analysis & Plotting
# ---------------------------------------------------------
# 1. Load Data & Inspection
diabetes = load_diabetes(as_frame=True)
df_diabetes = diabetes.frame

print("\n--- Task 6: Data Inspection ---")
print(f"Dataset Shape: {df_diabetes.shape}")
print(f"Features: {list(df_diabetes.columns)}")
print(f"Missing Values:\n{df_diabetes.isnull().sum()[0:3]}...") # Showing top 3 for brevity

# 2. Multi-axis Plot
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('AuraHealth Corp: Risk Factor Distributions', fontsize=14, fontweight='bold')

# Plot A: Scatter
ax1.scatter(df_diabetes['bmi'], df_diabetes['target'], color='#e74c3c', alpha=0.5, marker='x')
ax1.set_title('BMI vs Disease Progression')
ax1.set_xlabel('Standardized BMI')
ax1.set_ylabel('Progression Score')
ax1.grid(True, linestyle='--', alpha=0.6)

# Plot B: Histogram
ax2.hist(df_diabetes['age'], bins=15, color='#3498db', edgecolor='black')
ax2.set_title('Age Distribution')
ax2.set_xlabel('Standardized Age')
ax2.set_ylabel('Frequency')
ax2.grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.show() # Yeh graph screen par pop-up hoga