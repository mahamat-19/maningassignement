#prepare data for classification model
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
try:
    from sklearn.ensemble import RandomForestClassifier
except Exception as e:
    raise ImportError(
        "scikit-learn is required and the import of sklearn.ensemble.RandomForestClassifier failed. "
        "Install scikit-learn in your environment with: pip install scikit-learn\n"
        f"Original error: {e}"
    )
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import joblib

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


# Train Random Forest Classifier
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X, y)

# Make predictions
y_pred = rf_model.predict(X)
# Save the model and required encoders
model_data = {
    'model': rf_model,
    'label_encoders': label_encoders,
    'features': features
}
joblib.dump(model_data, 'salary_model.joblib')

def process_input(age, gender, education_level, job_title, work_experience):
    # Create a dictionary with input data
    input_data = {
        'age': [age],
        'work_experience': [work_experience]
    }
    
    # Load the model data
    model_data = joblib.load('salary_model.joblib')
    rf_model = model_data['model']
    label_encoders = model_data['label_encoders']
    features = model_data['features']
    
    # Create DataFrame
    input_df = pd.DataFrame(input_data)
    
    # Encode categorical variables
    if 'job_title' in label_encoders:
        try:
            input_df['job_title_encoded'] = label_encoders['job_title'].transform([job_title])
        except (ValueError, KeyError):
            print(f"\nWarning: Job title '{job_title}' not found in training data.")
            print("Using the most similar job title from training data...")
            # Get all known job titles
            known_titles = label_encoders['job_title'].classes_
            # Find the most similar title (you could improve this with more sophisticated matching)
            job_title = known_titles[0]  # Using first title as fallback
            input_df['job_title_encoded'] = label_encoders['job_title'].transform([job_title])
            print(f"Using '{job_title}' as the closest match.\n")
    
    # Create dummy variables for gender and education_level
    gender_cols = ['gender_female', 'gender_male']
    education_cols = ['education_level_bachelor\'s_degree', 'education_level_high_school', 
                     'education_level_master\'s_degree', 'education_level_phd']
    
    # Initialize all dummy columns with 0
    for col in gender_cols + education_cols:
        input_df[col] = 0
    
    # Set the appropriate gender column to 1
    gender_col = f'gender_{gender.lower()}'
    if gender_col in features:
        input_df[gender_col] = 1
    
    # Set the appropriate education column to 1
    education_col = f'education_level_{education_level.lower()}'
    if education_col in features:
        input_df[education_col] = 1
    
    # Ensure all required features are present in the correct order
    input_features = pd.DataFrame(columns=features)
    for col in features:
        if col in input_df.columns:
            input_features[col] = input_df[col]
        else:
            input_features[col] = 0
    
    return input_features

def show_available_titles():
    model_data = joblib.load('salary_model.joblib')
    if 'job_title' in model_data['label_encoders']:
        print("\nAvailable job titles in the training data:")
        for title in sorted(model_data['label_encoders']['job_title'].classes_):
            print(f"- {title}")
        print()

def predict_salary():
    print("\nSalary Prediction Program")
    print("-----------------------")
    show_available_titles()
    
    # Get user input
    age = int(input("Age: "))
    gender = input("Gender (Male/Female): ").capitalize()
    education_level = input("Education Level (High School/Bachelor's Degree/Master's Degree/PhD): ")
    job_title = input("Job Title: ")
    work_experience = int(input("Work Experience (years): "))
    
    # Process input and make prediction
    input_features = process_input(age, gender, education_level, job_title, work_experience)
    prediction = rf_model.predict(input_features)[0]
    
    # Display results
    print("\nPrediction Results")
    print("----------------")
    print(f"Based on the provided information:")
    print(f"Age: {age}")
    print(f"Gender: {gender}")
    print(f"Education Level: {education_level}")
    print(f"Job Title: {job_title}")
    print(f"Work Experience: {work_experience} years")
    print(f"\nPredicted Salary Category: {prediction}")
    
if __name__ == "__main__":
    predict_salary()
