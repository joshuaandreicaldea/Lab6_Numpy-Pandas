import numpy as np
import pandas as pd

STUDENT_NAME = "Joshua Caldea"
STUDENT_ID = 20250693

print("--- SNIPPET 16 ---")
np.random.seed(STUDENT_ID)
df16 = pd.DataFrame({'ConvertedComp': np.random.randint(40000, 150000, 5)})
df16['LogComp'] = np.log(df16['ConvertedComp'])
print(df16)

print("\n--- SNIPPET 17 ---")
np.random.seed(STUDENT_ID)
df17 = pd.DataFrame({
    'YearsCodePro': np.random.randint(0, STUDENT_ID % 20 + 10, 5),
    'ConvertedComp': np.random.randint(40000, 150000, 5)
})
corr_matrix = df17.corr()
print(corr_matrix)

print("\n--- SNIPPET 18 ---")
np.random.seed(STUDENT_ID)
df18 = pd.DataFrame({
    'EdLevel': ['Bachelor', 'Master', 'PhD', 'Bachelor', 'Master'],
    'ConvertedComp': np.random.randint(40000, 150000, 5)
})
summary = df18.groupby('EdLevel')['ConvertedComp'].agg(['mean', 'median', 'std']).reset_index()
print(summary)

print("\n--- SNIPPET 19 ---")
np.random.seed(STUDENT_ID)
df19 = pd.DataFrame({'ConvertedComp': np.random.randint(40000, 150000, 5)})
threshold = 110000
df19['HighPay'] = np.where(df19['ConvertedComp'] > threshold, 'Yes', 'No')
print(df19)

print("\n--- SNIPPET 20 ---")
np.random.seed(STUDENT_ID)
df20 = pd.DataFrame({
    'Country': ['Philippines', 'USA', 'UK', 'Canada', 'Germany'],
    'ConvertedComp': np.random.randint(40000, 150000, 5)
})
top_countries = df20.groupby('Country')['ConvertedComp'].agg(['mean', 'max'])
print(top_countries)