#prepare data for classification model
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

pf = pd.read_csv('final_cleaned_data 22.csv')

# normalize column names to lowercase and underscores for consistent access
pf.columns = pf.columns.str.strip().str.lower().str.replace(' ', '_')

# create dummies for gender and education_level if present
dummy_cols = [c for c in ['gender', 'education_level'] if c in pf.columns]
if dummy_cols:
    pf = pd.get_dummies(pf, columns=dummy_cols)

pf.to_csv('final_cleaned_data_classification.csv', index=False)

df_model = pf.copy()

# create salary category
def categorize_salary(salary):
    if salary < 60000:
        return 'Low'
    elif 60000 <= salary < 120000:
        return 'Medium'
    else:
        return 'High'
    
if 'salary' not in df_model.columns:
    raise KeyError("Expected a 'salary' column in the input CSV after normalization.")

df_model['salary_category'] = df_model['salary'].apply(categorize_salary)

print("salary category distribution:")
print(df_model['salary_category'].value_counts())

# encode remaining categorical variables if present (e.g., job_title)
label_encoders = {}
categorical_columns = [c for c in ['gender', 'education_level', 'job_title'] if c in df_model.columns]

for col in categorical_columns:
    # skip columns already one-hot encoded (they won't be present by original name)
    if df_model[col].dtype == object or df_model[col].dtype.name == 'category':
        le = LabelEncoder()
        df_model[col + '_encoded'] = le.fit_transform(df_model[col].astype(str))
        label_encoders[col] = le

# prepare feature matrix X and target y
# use numeric columns (which will include one-hot columns and encoded columns)
numeric_cols = df_model.select_dtypes(include=['number']).columns.tolist()
# remove raw salary from features if present
numeric_cols = [c for c in numeric_cols if c != 'salary']
X = df_model[numeric_cols].copy()
y = df_model['salary_category'].copy()

features = X.columns.tolist()

#split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")

# Train Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# Make predictions
y_pred = rf_model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, y_pred)
print(f"\n=== MODEL EVALUATION ===")
print(f"Accuracy: {accuracy:.4f}")

print("\n=== CONFUSION MATRIX ===")
cm = confusion_matrix(y_test, y_pred, labels=['Low', 'Medium', 'High'])
cm_df = pd.DataFrame(cm, index=['Low', 'Medium', 'High'], columns=['Low', 'Medium', 'High'])
print(cm_df)

print("\n=== CLASSIFICATION REPORT ===")
print(classification_report(y_test, y_pred))

# Feature importance
feature_importance = pd.DataFrame({
    'feature': features,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\n=== FEATURE IMPORTANCE ===")
print(feature_importance)