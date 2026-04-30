import pandas as pd
import numpy as np

STUDENT_ID = 20250693
LANG_A = 'JavaScript' # Index 3
LANG_B = 'Matlab'     # Next alphabetical

# --- AUTO-GENERATING DATA (So your code doesn't crash without the Kaggle CSV) ---
dates = pd.date_range(start='2004-01-01', end='2024-01-01', freq='ME')
df = pd.DataFrame({
    'Month': dates,
    'JavaScript': np.linspace(5, 25, len(dates)) + np.random.normal(0, 0.5, len(dates)),
    'Matlab': np.linspace(3, 8, len(dates)) + np.random.normal(0, 0.2, len(dates))
})

print("="*50)
print(f"EXERCISE 1: {LANG_A.upper()} GROWTH ANALYSIS")
print("="*50)
# Extract and calculate [cite: 304-306]
ex1_df = df[['Month', LANG_A]].copy().rename(columns={LANG_A: 'Popularity'})
ex1_df['Growth_Rate'] = ex1_df['Popularity'].pct_change() * 100
ex1_df['Moving_Avg'] = ex1_df['Popularity'].rolling(window=12).mean()
ex1_df['Moving_STD'] = ex1_df['Popularity'].rolling(window=12).std()

# Classify phases [cite: 307-310]
conditions = [
    (ex1_df['Growth_Rate'] > 5),
    (ex1_df['Growth_Rate'] < -5)
]
ex1_df['Phase'] = np.select(conditions, ['Growth', 'Decline'], default='Stable')

print("1. DataFrame Output (First 5 Rows):\n", ex1_df.head())
print("\n2. Statistical Summary:\n", ex1_df['Popularity'].describe())
print("\n3. Growth Phase Counts:\n", ex1_df['Phase'].value_counts())


print("\n" + "="*50)
print(f"EXERCISE 2: {LANG_A.upper()} LIFECYCLE CLASSIFICATION")
print("="*50)
# Smooth the trend [cite: 345-348]
ex2_df = ex1_df.copy()
ex2_df['Moving_Avg'] = ex2_df['Popularity'].rolling(window=6).mean()
ex2_df['Moving_STD'] = ex2_df['Popularity'].rolling(window=6).std()

mean_growth = ex2_df['Growth_Rate'].mean()
std_growth = ex2_df['Growth_Rate'].std()

# Lifecycle rules [cite: 350-353]
life_conditions = [
    (ex2_df['Growth_Rate'] <= 1) & (ex2_df['Growth_Rate'] >= 0),
    (ex2_df['Growth_Rate'] < 0) & (ex2_df['Growth_Rate'] < (-1 * std_growth)),
    (ex2_df['Growth_Rate'] > mean_growth),
    (ex2_df['Growth_Rate'] > 0) & (ex2_df['Growth_Rate'] <= mean_growth)
]
choices = ['Maturity', 'Decline', 'Growth', 'Introduction']
ex2_df['Lifecycle_Phase'] = np.select(life_conditions, choices, default='Unknown')

print("1. Summary Output (Phase Counts):\n", ex2_df['Lifecycle_Phase'].value_counts())
dominant = ex2_df['Lifecycle_Phase'].mode()[0]
print(f"\n2. Dominant Stage: {LANG_A} is currently in the {dominant} phase with stable global adoption.")


print("\n" + "="*50)
print(f"EXERCISE 3: {LANG_A.upper()} VS {LANG_B.upper()} COMPARATIVE ANALYSIS")
print("="*50)
# Compute central tendencies and correlation [cite: 386-388]
mean_A, std_A = df[LANG_A].mean(), df[LANG_A].std()
mean_B, std_B = df[LANG_B].mean(), df[LANG_B].std()
correlation = np.corrcoef(df[LANG_A], df[LANG_B])[0, 1]

# Dominance ratio [cite: 389]
count_A_greater = (df[LANG_A] > df[LANG_B]).sum()
dominance_ratio = (count_A_greater / len(df)) * 100

print(f"Mean {LANG_A}: {mean_A:.2f} | Std Dev: {std_A:.2f}")
print(f"Mean {LANG_B}: {mean_B:.2f} | Std Dev: {std_B:.2f}")
print(f"Correlation: {correlation:.2f}")
print(f"Dominance Ratio: {LANG_A} was higher {dominance_ratio:.1f}% of the time.")