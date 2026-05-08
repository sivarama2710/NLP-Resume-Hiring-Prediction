import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from embedding import EmbeddingManager

# Predefined job descriptions (Contextual Matching)
JOB_DESCRIPTIONS = {
    "Data Scientist": "We are looking for a Data Scientist with strong skills in Python, Machine Learning, Deep Learning, SQL, Pandas, and Scikit-Learn. Must have experience building models.",
    "AI Researcher": "Seeking an AI Researcher. Requirements include Python, PyTorch, TensorFlow, NLP, Transformers, and Computer Vision. Mathematical foundations are key.",
    "Software Engineer": "Software Engineer needed. React, Java, Python, SQL, C++, Kubernetes, Docker, and AWS experience preferred. Git required.",
    "Cybersecurity Analyst": "Requires Cybersecurity Analyst. Skills needed: Python, Networking, Penetration Testing, Linux, Firewalls, SIEM, Cryptography."
}

# Skill gap dictionary mappings
JOB_SKILLS = {
    "Data Scientist": ["python", "machine learning", "deep learning", "sql", "pandas", "scikit-learn", "tableau", "r", "statistics"],
    "AI Researcher": ["python", "pytorch", "tensorflow", "nlp", "transformers", "computer vision", "mathematics", "cuda"],
    "Software Engineer": ["react", "java", "python", "sql", "c++", "kubernetes", "docker", "aws", "git", "javascript"],
    "Cybersecurity Analyst": ["python", "networking", "penetration testing", "linux", "firewalls", "siem", "cryptography", "wireshark"]
}

class ResumeMatcher:
    def __init__(self, use_transformer=True):
        self.embedder = EmbeddingManager(use_transformer=use_transformer)
        
    def compute_match_score(self, resume_text, job_role):
        """
        Computes cosine similarity between candidate's skills and predefined job description.
        Returns match score as a percentage 0-100.
        Transformer Upgrade: using Sentence-BERT outputs contextual embeds.
        """
        job_desc = JOB_DESCRIPTIONS.get(job_role, "")
        if not job_desc:
            return 0.0
            
        resume_emb = self.embedder.get_embedding(resume_text).reshape(1, -1)
        job_emb = self.embedder.get_embedding(job_desc).reshape(1, -1)
        
        score = cosine_similarity(resume_emb, job_emb)[0][0]
        # Transformers tend to give higher baseline cosine similarities, 
        # so scaling dynamically helps interpretation for UX
        score_percent = max(0, min(100, score * 100))
        return round(score_percent, 2)
        
    def skill_gap_analysis(self, resume_skills, job_role):
        """
        Compares candidate expected vs actual skills to output Matched/Missing Skills.
        """
        target_skills = JOB_SKILLS.get(job_role, [])
        resume_skills_list = [s.strip().lower() for s in resume_skills.split(",")]
        
        # Matching heuristics
        matched_skills = []
        for target in target_skills:
            if any(target in rs or rs in target for rs in resume_skills_list):
                matched_skills.append(target)
                
        missing_skills = [s for s in target_skills if s not in matched_skills]
        
        if missing_skills:
            recommendation = f"Add {', '.join(missing_skills[:2])} to improve match."
        else:
            recommendation = "You have the core skills for this role."
            
        return {
            "matched_skills": [s.title() for s in matched_skills],
            "missing_skills": [s.title() for s in missing_skills],
            "recommendation": recommendation
        }

if __name__ == "__main__":
    matcher = ResumeMatcher(use_transformer=True)
    print("Match Details:", matcher.skill_gap_analysis("Python, Machine Learning", "Data Scientist"))
    print("Match Score:", matcher.compute_match_score("Python, Machine Learning", "Data Scientist"), "%")
