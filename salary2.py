import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure `df` is defined: try loading from a CSV named 'data.csv', otherwise create a sample DataFrame.
# Adjust the file name or loading logic as needed for your actual dataset.
df = pd.read_csv('final_cleaned_data 22.csv')
# Bivariate Analysis
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Salary vs Experience scatterplot
axes[0].scatter(df['work Experience'], df['Salary'], alpha=0.5, color='blue')
axes[0].set_title('Salary vs Work Experience')
axes[0].set_xlabel('Work Experience (Years)')
axes[0].set_ylabel('Salary ($)')

# Calculate correlation
correlation = df['work Experience'].corr(df['Salary'])
axes[0].text(0.05, 0.95, f'Correlation: {correlation:.3f}', transform=axes[0].transAxes, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white"))

# Salary vs Education Level boxplot
edu_order = ['High School', 'Bachelor\'s Degree', 'Master\'s Degree']
sns.boxplot(data=df, x='Education Level', y='Salary', ax=axes[1], order=edu_order)
axes[1].set_title('Salary by Education Level')
axes[1].set_xticklabels(axes[1].get_xticklabels(), rotation=45)

# Salary vs Gender boxplot
sns.boxplot(data=df, x='Gender', y='Salary', ax=axes[2])
axes[2].set_title('Salary by Gender')

plt.tight_layout()
plt.show()

# Calculate average salaries by education and gender
print("\n=== SALARY ANALYSIS BY EDUCATION ===")
edu_salary = df.groupby('Education Level')['Salary'].agg(['mean', 'std', 'count'])
print(edu_salary.round(0))

print("\n=== SALARY ANALYSIS BY GENDER ===")
gender_salary = df.groupby('Gender')['Salary'].agg(['mean', 'std', 'count'])
print(gender_salary.round(0))
