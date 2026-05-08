import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import joblib

from preprocessing import load_and_preprocess_data
from embedding import EmbeddingManager

def train_model(use_transformer=True):
    """
    Trains a classification model using text embeddings + numerical features
    to predict Recruiter Decision (1=Hire, 0=Reject).
    Saves model mapping to 'resume_classifier.pkl'.
    """
    print("Loading datasets...")
    try:
        df = load_and_preprocess_data("resumes_data.csv")
    except Exception as e:
        print(f"Error loading data: {e}")
        return None
        
    print("Generating Feature Embeddings...")
    embedder = EmbeddingManager(use_transformer=use_transformer)
    embeddings = embedder.fit_transform(df['Skills'].astype(str).tolist())
    
    # Extract numerical / structural features
    # Order matched closely with App logic
    num_features = df[['Experience (Years)', 'Projects Count', 'AI Score (0-100)', 'Job Role_Encoded']].values
    
    # Combine Embeddings with numerical columns
    X = np.hstack((num_features, embeddings))
    y = df['Recruiter Decision'].values
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training RandomForestClassifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X_train, y_train)
    
    print("---------------------------------")
    print("Evaluating Machine Learning Model")
    print("---------------------------------")
    y_pred = clf.predict(X_test)
    
    print(f"Accuracy : {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.2f}")
    print(f"Recall   : {recall_score(y_test, y_pred, zero_division=0):.2f}")
    print(f"F1-Score : {f1_score(y_test, y_pred, zero_division=0):.2f}")
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    joblib.dump(clf, "resume_classifier.pkl")
    print("Model Pipeline saved successfully as 'resume_classifier.pkl'")
    
    return clf

def predict_decision(features_dict, skills_text, use_transformer=True):
    """
    Called by app inference: 
    Inject numerical logic + embeddings returning 'Hire' or 'Reject'
    """
    import os
    if not os.path.exists("resume_classifier.pkl"):
        return "Model not trained yet."
        
    clf = joblib.load("resume_classifier.pkl")
    embedder = EmbeddingManager(use_transformer=use_transformer)
    
    # Generate Embedding for single input
    emb = embedder.get_embedding(skills_text).reshape(1, -1)
    
    # Format structural
    num_f = np.array([[
        features_dict.get('Experience (Years)', 0.0),
        features_dict.get('Projects Count', 0),
        features_dict.get('AI Score (0-100)', 0.0),
        features_dict.get('Job Role_Encoded', 0)
    ]])
    
    X_inference = np.hstack((num_f, emb))
    prediction = clf.predict(X_inference)[0]
    
    return "Hire" if prediction == 1 else "Reject"

if __name__ == "__main__":
    train_model(use_transformer=True)
