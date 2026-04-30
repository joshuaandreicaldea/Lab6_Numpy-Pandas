# Step 1: Import NumPy
import numpy as np

# Step 2: Create a 1D array representing years of experience
years_exp = np.array([1, 3, 5, 7, 10])
print("Years of Experience:", years_exp)

# Step 3: Create a 2D array representing sample salaries (in thousands)
salaries = np.array([[50, 60, 70], [80, 90, 100]])
print("Salary Matrix:\n", salaries)

# Step 4: Create an array of zeros and ones for placeholder analysis
zeros_array = np.zeros((2, 2)) # 2x2 zeros
ones_array = np.ones((2, 3)) # 2x3 ones
print("Zeros Array:\n", zeros_array)
print("Ones Array:\n", ones_array)

# --- Try It (Section 1) ---
# Add 2 more sample data points to years_exp and salaries.
years_exp_updated = np.append(years_exp, [12, 15])
salaries_updated = np.array([[50, 60, 70, 80, 90], [80, 90, 100, 110, 120]])
print("\n[Try It] Updated Years of Experience:", years_exp_updated)
print("[Try It] Updated Salary Matrix:\n", salaries_updated)

# Create a 3x3 identity matrix.
identity_matrix = np.eye(3)
print("[Try It] 3x3 Identity Matrix:\n", identity_matrix)


print("\n--- 2. Array Operations ---")
# Step 1: Element-wise addition
exp_plus_5 = years_exp + 5 # Add 5 years to all experience values
print("Years + 5:", exp_plus_5)

# Step 2: Element-wise multiplication
exp_times_2 = years_exp * 2 # Multiply all values by 2
print("Years * 2:", exp_times_2)

# Step 3: Dot product (simulate salary projections)
sample1 = np.array([1, 2, 3])
sample2 = np.array([4, 5, 6])
dot_result = np.dot(sample1, sample2)
print("Dot Product:", dot_result)

# --- Try It (Section 2) ---
# Experiment with subtraction and division.
print("\n[Try It] Years - 2:", years_exp - 2)
print("[Try It] Salaries / 10:\n", salaries / 10)

# Apply np.exp() or np.log() on arrays.
print("[Try It] np.log(years_exp):", np.log(years_exp))


print("\n--- 3. Indexing and Slicing ---")
# Step 1: Access individual element
print("First year of experience:", years_exp[0])

# Step 2: Slice arrays
print("First two salaries:", salaries[0, :2]) # First two elements of first row

# Step 3: Access all rows for a specific column
print("Second column salaries:", salaries[:, 1])

# Step 4: Negative indexing
print("Last year of experience:", years_exp[-1])

# --- Try It (Section 3) ---
# Reverse arrays using slicing.
print("\n[Try It] Reversed years of experience:", years_exp[::-1])

# Slice 2D arrays for subgroups of salaries.
print("[Try It] Subgroup (first 2 rows, first 2 cols):\n", salaries[:2, :2])


print("\n--- 4. Reshaping and Dimensions ---")
# Step 1: Reshape 1D array into 2x3 matrix for batch analysis
reshaped_exp = np.reshape(np.arange(1, 7), (2, 3))
print("Reshaped Experience Array:\n", reshaped_exp)

# Step 2: Flatten 2D arrays back into 1D
flattened_exp = reshaped_exp.flatten()
print("Flattened Array:", flattened_exp)

# Step 3: Transpose example
print("Transposed Array:\n", reshaped_exp.T)

# --- Try It (Section 4) ---
# Reshape into different dimensions for modeling with real datasets.
reshaped_different = np.reshape(np.arange(1, 13), (3, 4))
print("\n[Try It] Reshaped into 3x4 Matrix:\n", reshaped_different)