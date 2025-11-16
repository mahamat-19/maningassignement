import scipy.stats as stats
import statistics as st
import pandas as pd

"""Hypothesis tests - Two-sample tests"""
#Task 4
pf = pd.read_csv('final_cleaned_data 22.csv')
# H0: The difference between the the salaries of the male and female employees is 0.
# H1: The difference between the salaries of the male and female employees significantly differs 
#p_value > 0.05 -> we keep H0
# Hypothesis Testing: Gender Salary Difference
male_salaries = pf[pf['Gender'] == 'Male']['Salary']
female_salaries = pf[pf['Gender'] == 'Female']['Salary']

print("=== HYPOTHESIS TESTING: GENDER SALARY DIFFERENCE ===")
print(f"Male sample size: {len(male_salaries)}")
print(f"Female sample size: {len(female_salaries)}")
print(f"Male mean salary: ${male_salaries.mean():,.0f}")
print(f"Female mean salary: ${female_salaries.mean():,.0f}")
print(f"Salary difference: ${male_salaries.mean() - female_salaries.mean():,.0f}")

# Perform t-test
t_stat, p_value = stats.ttest_ind(male_salaries, female_salaries, equal_var=False)

print(f"\nT-test Results:")
print(f"T-statistic: {t_stat:.4f}")
print(f"P-value: {p_value:.4e}")

if p_value > 0.05:
    print("Conclusion: H0: There is no difference between the salaries of the male and female employees.")
else:
    print("Conclusion: H1: There is a difference between the salaries of the male and female employees.")