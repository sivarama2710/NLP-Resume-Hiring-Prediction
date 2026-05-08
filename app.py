import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

from preprocessing import process_single_input
from matching import ResumeMatcher
from model import predict_decision

# Page configuration
st.set_page_config(page_title="Resume-Job Matcher", layout="wide", page_icon="📄")

st.markdown("""
<style>
    .reportview-container { background: #f0f2f6; }
    .main { background-color: #ffffff; padding: 2rem; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }
    h1 { color: #2c3e50; }
    .stButton>button { background-color: #3498db; color: white; border-radius: 5px; }
    .stButton>button:hover { background-color: #2980b9; color: white; }
    .metric-box { padding: 1.5rem; border-radius: 8px; margin-bottom: 1rem; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    .score-high { background-color: #d4edda; color: #155724; border: 1px solid #c3e6cb; }
    .score-med { background-color: #fff3cd; color: #856404; border: 1px solid #ffeeba; }
    .score-low { background-color: #f8d7da; color: #721c24; border: 1px solid #f5c6cb; }
    .hire { background-color: #cce5ff; color: #004085; border: 1px solid #b8daff; }
    .reject { background-color: #e2e3e5; color: #383d41; border: 1px solid #d6d8db; }
</style>
""", unsafe_allow_html=True)

st.title("📄 Automated Resume-Job Description Matching System")
st.markdown("**Powered by Contextual Embeddings and Transformers**")

st.sidebar.header("Configuration")
st.sidebar.markdown("Choose Embedding Technique:")
use_transformer = st.sidebar.radio("NLP Model", ["Sentence-BERT (all-MiniLM-L6-v2)", "TF-IDF (Baseline)"]) == "Sentence-BERT (all-MiniLM-L6-v2)"

st.sidebar.markdown("---")
st.sidebar.info("This system matches your skills & profile against required Job descriptions and provides a ML prediction of hiring viability.")

# Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Candidate Details")
    skills_input = st.text_area("Skills (comma-separated)", "Python, Machine Learning, SQL, Pandas", height=100)
    exp_input = st.number_input("Experience (Years)", min_value=0.0, max_value=50.0, value=2.0, step=0.5)
    proj_input = st.number_input("Projects Count", min_value=0, max_value=100, value=3, step=1)
    
with col2:
    st.subheader("Target Role")
    role_input = st.selectbox("Job Role", [
        "Data Scientist", 
        "AI Researcher", 
        "Software Engineer", 
        "Cybersecurity Analyst"
    ])
    
    # Adding placeholders that simulate some of the other dataset columns
    educ_input = st.selectbox("Education Level", ["BSc", "MSc", "PhD", "BTech", "MTech"])
    cert_input = st.selectbox("Certifications", ["None", "AWS Certified", "Coursera ML", "Azure Security", "GCP Data Engineer", "CEH", "CISSP"])
    ai_score_input = st.slider("AI Interview Score (0-100)", 0, 100, 75)

if st.button("Evaluate Candidate", use_container_width=True):
    
    st.markdown("---")
    res_col1, res_col2 = st.columns(2)
    
    with st.spinner("Analyzing profile using NLP..."):
        try:
            # 1. Matching Logic
            matcher = ResumeMatcher(use_transformer=use_transformer)
            match_score = matcher.compute_match_score(skills_input, role_input)
            
            # Formatting CSS style based on score
            if match_score >= 70: style_class = "score-high"
            elif match_score >= 40: style_class = "score-med"
            else: style_class = "score-low"
            
            with res_col1:
                st.markdown(f'<div class="metric-box {style_class}"><h3>Match Score</h3><h1>{match_score}%</h1></div>', unsafe_allow_html=True)
            
            # 2. Predictive ML Model
            # Map inputs to format expected by the model
            input_dict = {
                "Skills": skills_input,
                "Experience (Years)": exp_input,
                "Projects Count": proj_input,
                "Job Role": role_input,
                "Education": educ_input,
                "Certifications": cert_input,
                "AI Score (0-100)": ai_score_input
            }
            
            try:
                processed_input = process_single_input(input_dict)
                prediction = predict_decision(processed_input, skills_input, use_transformer=use_transformer)
                
                pred_class = "hire" if prediction == "Hire" else "reject"
                with res_col2:
                    st.markdown(f'<div class="metric-box {pred_class}"><h3>ML Prediction</h3><h1>{prediction}</h1></div>', unsafe_allow_html=True)
            except Exception as e:
                with res_col2:
                    st.error(f"Please ensure generated datasets & models exist. Error: {e}")
                prediction = None

            # 3. Skill Gap Analysis
            st.subheader("Skill Gap Analysis")
            gap_analysis = matcher.skill_gap_analysis(skills_input, role_input)
            
            gap_col1, gap_col2 = st.columns(2)
            with gap_col1:
                st.success("**Matched Skills:**")
                for s in gap_analysis['matched_skills']: st.markdown(f"- {s}")
                if not gap_analysis['matched_skills']: st.markdown("- None")
            
            with gap_col2:
                st.error("**Missing Skills:**")
                for s in gap_analysis['missing_skills']: st.markdown(f"- {s}")
                if not gap_analysis['missing_skills']: st.markdown("- None")
                
            st.info(f"💡 **Recommendation:** {gap_analysis['recommendation']}")
            
            if prediction is not None:
                st.markdown("### Explainability")
                explain_text = (f"The candidate achieved a Match Score of **{match_score}%** against the {role_input} profile. "
                                f"With **{exp_input} years** of experience and an AI Interview score of **{ai_score_input}**, "
                                f"the ML Model predicted a **{prediction}** decision. ")
                st.write(explain_text)

        except Exception as e:
            st.error(f"An error occurred: {e}. Ensure you have run data generation and model training scripts.")

st.markdown("---")
st.markdown("**(Local Setup)** To run fully local: `python generate_data.py` => `python model.py` => `streamlit run app.py`")
