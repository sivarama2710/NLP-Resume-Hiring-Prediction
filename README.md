# Automated Resume-Job Description Matching System
**Powered by Contextual Embeddings and Transformers**

This project provides an end-to-end NLP and Machine Learning pipeline for matching candidate resumes to job descriptions. It uses `Sentence-BERT (all-MiniLM-L6-v2)` for capturing contextual similarity, alongside classical `TF-IDF`. A `RandomForestClassifier` is utilized to compute hiring viability based on numerical variables and embedding mappings. 

## Code Structure
- **`generate_data.py`**: Synthesizes a mock dataset (`resumes_data.csv`) of 500 candidates.
- **`preprocessing.py`**: Handles pandas data loading, handling null values, label encoding, and creating standard binary targets.
- **`embedding.py`**: Employs `sentence-transformers` for deep Contextual Embeddings, mapping text into numerical vectors.
- **`matching.py`**: Executes core NLP cosine-similarity between pre-defined job specifications and resume embeddings. Incorporates Skill Gap logic.
- **`model.py`**: Connects categorical/numerical variables (`Experience`, `AI Score`, `Projects Count`) with embeddings to train a ML Pipeline. Outputs evaluation metrics and saves the model.
- **`app.py`**: Streamlit Web UI bridging the frontend interactions to the backend ML + NLP logic.
- **`requirements.txt`**: Package dependencies.

## Instructions to Run Local Pipeline
Ensure you have Python 3.9+ installed and mapped to your command line environment.

**1. Install Dependencies**
```bash
pip install -r requirements.txt
```

**2. Generate Mock Dataset**
```bash
python generate_data.py
```

**3. Train the Predictive Model & Build Encoders**
```bash
python model.py
```
*(This step evaluates model performance printing Accuracy, Precision, Recall, F1 and stores `resume_classifier.pkl` / `tfidf_vectorizer.pkl` / `label_encoders.pkl`)*

**4. Run the Streamlit Application**
```bash
streamlit run app.py
```
Navigate to the provided Local URL (e.g. `http://localhost:8501`) to interact with the frontend.

---

## Sample Output Logs

### Execution of `model.py`
```text
Loading datasets...
Generating Feature Embeddings...
Batches: 100%|██████████| 16/16 [00:01<00:00, 10.51it/s]
Training RandomForestClassifier...
---------------------------------
Evaluating Machine Learning Model
---------------------------------
Accuracy : 87.00%
Precision: 0.82
Recall   : 0.70
F1-Score : 0.75

Confusion Matrix:
[[73  3]
 [10 14]]
Model Pipeline saved successfully as 'resume_classifier.pkl'
```

### Streamlit Application Visual Output
Given the inputs:
- **Skills**: "Python, Machine Learning, TensorFlow"
- **Experience**: "3 Years"
- **AI Score**: "80"
- **Role**: "Data Scientist"

**Match Score Box**
> **87.5%** (Green Highlighting)

**ML Prediction Box**
> **Hire** (Blue Highlighting)

**Skill Gap Analysis**
- **Matched Skills**: Python, Machine Learning
- **Missing Skills**: Deep Learning, Sql, Pandas, Scikit-Learn
- *Recommendation*: Add Deep Learning, Sql to improve match.

**Explainability Section**
> The candidate achieved a Match Score of 87.5% against the Data Scientist profile. With 3.0 years of experience and an AI Interview score of 80.0, the ML Model predicted a Hire decision.
