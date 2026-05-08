import pandas as pd
import numpy as np
import random
import os

def generate_synthetic_data(num_samples=500):
    np.random.seed(42)
    random.seed(42)

    roles = ["Data Scientist", "AI Researcher", "Software Engineer", "Cybersecurity Analyst"]
    educations = ["BSc", "MSc", "PhD", "BTech", "MTech"]
    certs = ["None", "AWS Certified", "Coursera ML", "Azure Security", "GCP Data Engineer", "CEH", "CISSP"]
    
    # Skill pools per role to make it somewhat realistic
    skills_pool = {
        "Data Scientist": ["Python", "SQL", "Machine Learning", "Tableau", "Pandas", "Scikit-Learn", "Deep Learning", "R", "Statistics"],
        "AI Researcher": ["Python", "PyTorch", "TensorFlow", "NLP", "Computer Vision", "Transformers", "Mathematics", "CUDA"],
        "Software Engineer": ["Java", "Python", "C++", "JavaScript", "React", "Docker", "Kubernetes", "AWS", "Git", "SQL"],
        "Cybersecurity Analyst": ["Python", "Linux", "Networking", "Penetration Testing", "SIEM", "Wireshark", "Firewalls", "Cryptography"]
    }

    first_names = ["James", "Mary", "John", "Patricia", "Robert", "Jennifer", "Michael", "Linda", "William", "Elizabeth"]
    last_names = ["Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller", "Davis", "Rodriguez", "Martinez"]

    data = []
    
    for i in range(1, num_samples + 1):
        role = random.choice(roles)
        
        # Pick 3 to 6 skills from the relevant pool, maybe some random from others
        primary_skills = random.sample(skills_pool[role], k=random.randint(3, 6))
        # 20% chance to add a random skill from outside their primary role
        if random.random() < 0.2:
            other_roles = [r for r in roles if r != role]
            other_role = random.choice(other_roles)
            primary_skills.append(random.choice(skills_pool[other_role]))
            
        skills_str = ", ".join(primary_skills)
        
        exp_years = np.random.randint(0, 15)
        education = random.choice(educations)
        cert = random.choice(certs)
        salary_exp = np.random.randint(50000, 200000)
        proj_count = np.random.randint(0, 10)
        ai_score = np.random.randint(30, 100)
        
        # Simple heuristic for Recruiter Decision
        # Needs decent experience, some projects, and good AI score
        hire_chance = 0.1
        if exp_years >= 2 and proj_count >= 2:
            hire_chance += 0.3
        if ai_score >= 70:
            hire_chance += 0.3
        if len(primary_skills) >= 4:
            hire_chance += 0.2
            
        decision = 1 if random.random() < hire_chance else 0
        
        name = f"{random.choice(first_names)} {random.choice(last_names)}"
        
        # Introduce some missing values randomly to meet the requirement
        if random.random() < 0.05:
            exp_years = np.nan
        if random.random() < 0.05:
            cert = np.nan
            
        data.append({
            "Resume_ID": f"RES_{i:04d}",
            "Name": name,
            "Skills": skills_str,
            "Experience (Years)": exp_years,
            "Education": education,
            "Certifications": cert,
            "Job Role": role,
            "Recruiter Decision": decision,
            "Salary Expectation ($)": salary_exp,
            "Projects Count": proj_count,
            "AI Score (0-100)": ai_score
        })

    df = pd.DataFrame(data)
    
    # Save dataset
    output_path = "resumes_data.csv"
    df.to_csv(output_path, index=False)
    print(f"Dataset generated with {num_samples} records and saved to {output_path}")

if __name__ == "__main__":
    generate_synthetic_data(500)
