import numpy as np
import pandas as pd

# Re-defining arrays from Part 1 so this runs independently
years_exp = np.array([1, 3, 5, 7, 10])
salaries = np.array([[50, 60, 70], [80, 90, 100]])

print("\n--- 5. Broadcasting in NumPy ---")
bonus = np.array([5, 10, 15])
salaries_with_bonus = salaries + bonus 
print("Salaries after bonus: \n", salaries_with_bonus)
# Try It
print("\n[Try It] Salaries after 5% scaling:\n", salaries * 1.05)


print("\n--- 6. Statistical Operations ---")
print("Mean experience:", np.mean(years_exp))
print("Std deviation of experience:", np.std(years_exp))
print("Max salary:", np.max(salaries), "Min salary:", np.min(salaries))
print("Sum of all salaries:", np.sum(salaries))
# Try It
print("\n[Try It] Median experience:", np.median(years_exp))
print("[Try It] 75th percentile of salaries:", np.percentile(salaries, 75))


print("\n--- 7. NumPy Functions on Arrays ---")
angles = np.array([0, np.pi/4, np.pi/2])
print("Sine of angles:", np.sin(angles))
print("Cosine of angles:", np.cos(angles))
salary_sums = np.apply_along_axis(np.sum, 1, salaries)
print("Sum of Salaries per person:", salary_sums)
# Try It
print("\n[Try It] Square root of years_exp:", np.sqrt(years_exp))
def add_custom_bonus(row): return row + 20
print("[Try It] Custom +20 bonus applied per row:\n", np.apply_along_axis(add_custom_bonus, 1, salaries))


print("\n--- 8. Integrating NumPy and Pandas for Analysis ---")
data = np.random.randint(1, 50, size=(5, 3))
df_data = pd.DataFrame(data, columns=['X', 'Y', 'Z']) 
df_data['Log_X'] = np.log(df_data['X'])
df_data['Sqrt_Y'] = np.sqrt(df_data['Y'])
print("DataFrame with NumPy Transformations:\n", df_data)
print("\nCorrelation Matrix:\n", df_data.corr())
# Try It
print("\n[Try It] Mean of Column X:", np.mean(df_data['X']))
df_data['Square_Z'] = np.square(df_data['Z'])
print("[Try It] DataFrame with Squared Z:\n", df_data)


print("\n--- 9. Importing and Summarizing Data Using Pandas ---")
df_data.to_csv('sample_data.csv', index=False)
print("Data saved to 'sample_data.csv'.")
df_imported = pd.read_csv('sample_data.csv')
print("\nImported DataFrame: \n", df_imported)
print("\nSummary Statistics:\n", df_imported.describe())
print("\nColumn Means:\n", df_imported.mean())
print("\nColumn Standard Deviations:\n", df_imported.std())
# Try It
df_imported['Sum_XY'] = df_imported['X'] + df_imported['Y']
df_imported.to_csv('sample_data_modified.csv', index=False)
print("\n[Try It] Modified Data Saved! Updated dataframe:\n", df_imported[['X', 'Y', 'Sum_XY']].head())


print("\n--- 10. Data Grouping and Aggregation ---")
# Generating fake Kaggle data so the code doesn't crash looking for a CSV
fake_survey_data = {
    'Country': ['USA', 'UK', 'USA', 'India', 'Canada'],
    'EdLevel': ['Bachelor', 'Master', 'PhD', 'Bachelor', 'Master'],
    'YearsCodePro': [5, 12, 8, 2, 15],
    'ConvertedComp': [80000, 120000, 95000, 40000, 110000]
}
df_kaggle = pd.DataFrame(fake_survey_data)
print("Loaded Dataset:\n", df_kaggle.head())

df_subset = df_kaggle[['Country', 'EdLevel', 'YearsCodePro', 'ConvertedComp']]
df_clean = df_subset.dropna()

df_clean['ExperienceLevel'] = np.where(df_clean['YearsCodePro'] >= 10, 'Senior', 'Junior')
grouped_data = df_clean.groupby(['Country', 'ExperienceLevel'])['ConvertedComp'].mean()
print("\nGrouped Average Salary:\n", grouped_data.head())

grouped_data = grouped_data.reset_index()
print("\nFormatted Grouped Data:\n", grouped_data.head())

# Try It
print("\n[Try It] Grouped by EdLevel (Median Salary):\n", df_clean.groupby('EdLevel')['ConvertedComp'].median())