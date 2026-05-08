import pandas as pd
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def load_and_preprocess_data(file_path="resumes_data.csv"):
    """
    Loads dataset, handles missing values, converts text to lowercase,
    encodes categorical variables, and maps target to binary.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}. Please run generate_data.py first.")
        
    df = pd.read_csv(file_path)
    
    # 1. Handle missing values
    if 'Experience (Years)' in df.columns:
        df['Experience (Years)'] = df['Experience (Years)'].fillna(df['Experience (Years)'].median())
    if 'Certifications' in df.columns:
        df['Certifications'] = df['Certifications'].fillna("None")
    
    # 2. Convert "Skills" column into clean lowercase text
    if 'Skills' in df.columns:
        df['Skills'] = df['Skills'].astype(str).str.lower()
    
    # 3. Encode categorical variables
    label_encoders = {}
    for col in ['Job Role', 'Education', 'Certifications']:
        if col in df.columns:
            le = LabelEncoder()
            # We add a generic 'Unknown' class to handle unseen data during inference
            df[f'{col}_Encoded'] = le.fit_transform(df[col].astype(str))
            
            # Store classes natively array
            classes_with_unknown = list(le.classes_)
            if 'Unknown' not in classes_with_unknown:
                classes_with_unknown.append('Unknown')
            le.classes_ = pd.Series(classes_with_unknown).values
            label_encoders[col] = le

    # 4. Convert "Recruiter Decision" into binary (Hire = 1, Reject = 0)
    if 'Recruiter Decision' in df.columns:
        df['Recruiter Decision'] = df['Recruiter Decision'].apply(
            lambda x: 1 if str(x).lower() in ['1', 'hire', 'yes', 'true'] else 0
        )
    
    # Save encoders for Streamlit app
    joblib.dump(label_encoders, "label_encoders.pkl")
    
    return df

def process_single_input(input_data_dict, encoders_path="label_encoders.pkl"):
    """
    Processes a single dictionary mapping (used from Streamlit app)
    """
    le_dict = joblib.load(encoders_path)
    
    processed = {}
    # Lowercase skills
    processed['Skills'] = str(input_data_dict.get('Skills', '')).lower()
    processed['Experience (Years)'] = float(input_data_dict.get('Experience (Years)', 0.0))
    processed['Projects Count'] = int(input_data_dict.get('Projects Count', 0))
    processed['AI Score (0-100)'] = float(input_data_dict.get('AI Score (0-100)', 0.0))
    
    # Encode categorical features
    for col in ['Job Role', 'Education', 'Certifications']:
        val = str(input_data_dict.get(col, 'Unknown'))
        le = le_dict[col]
        if val not in le.classes_:
            val = 'Unknown'
            
        # Try to transform
        # We manually map if 'Unknown' to avoid error
        idx = list(le.classes_).index(val)
        processed[f'{col}_Encoded'] = idx
        
    return processed

if __name__ == "__main__":
    df = load_and_preprocess_data()
    print("Preprocessing complete. Data shape:", df.shape)
    print("Sample:\n", df.head(2))
