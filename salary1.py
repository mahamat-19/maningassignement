import pandas as pd
import matplotlib.pyplot as plt
# Load your data into a DataFrame (update 'your_data.csv' to your actual file)
df = pd.read_csv('final_cleaned_data 22.csv')

# Set up the plotting style
# Age histogram
plt.figure(figsize=(6, 4))
plt.hist(df['Age'], bins=20, color='skyblue', edgecolor='black', alpha=0.7)
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.show()
plt.savefig("age_histogram.png")
plt.close()

# Work Experience histogram
plt.figure(figsize=(6, 4))
plt.hist(df['work Experience'], bins=20, color='lightgreen', edgecolor='black', alpha=0.7)
plt.title('Work Experience Distribution')
plt.xlabel('Years of Experience')
plt.ylabel('Frequency')
plt.show()
plt.savefig("work_experience_histogram.png")
plt.close()

# Salary histogram
plt.figure(figsize=(6, 4))
plt.hist(df['Salary'], bins=30, color='lightcoral', edgecolor='black', alpha=0.7)
plt.title('Salary Distribution')
plt.xlabel('Salary ($)')
plt.ylabel('Frequency')
plt.show()
plt.savefig("salary_histogram.png")
plt.close()

# Salary boxplot
plt.figure(figsize=(5, 5))
df['Salary'].plot(kind="box", vert=True)
plt.title("Salary - Boxplot")
plt.ylabel("Salary ($)")
plt.show()
plt.savefig("salary_boxplot.png")
plt.close()

# Gender countplot
gender_counts = df['Gender'].value_counts()
plt.figure(figsize=(6, 4))
plt.bar(gender_counts.index, gender_counts.values, color=['lightblue', 'lightpink'])
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.show()
plt.savefig("gender_distribution.png")
plt.close()

# Education Level countplot
edu_counts = df['Education Level'].value_counts()
plt.figure(figsize=(6, 4))
plt.bar(edu_counts.index, edu_counts.values, color=['blue', 'green', 'gray'])
plt.title('Education Level Distribution')
plt.xlabel('Education Level')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
plt.savefig("education_level_distribution.png")
plt.close()

# Basic statistics
print("\n=== BASIC STATISTICS ===")
print(f"Age - Mean: {df['Age'].mean():.1f}, Std: {df['Age'].std():.1f}")
print(f"Work Experience - Mean: {df['work Experience'].mean():.1f}, Std: {df['work Experience'].std():.1f}")
print(f"Salary - Mean: ${df['Salary'].mean():,.0f}, Std: ${df['Salary'].std():,.0f}")
print(f"Gender Distribution:\n{df['Gender'].value_counts()}")
print(f"Education Level Distribution:\n{df['Education Level'].value_counts()}")