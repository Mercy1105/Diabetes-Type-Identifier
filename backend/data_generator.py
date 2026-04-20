import pandas as pd
import numpy as np
import random

def generate_synthetic_data(num_samples=1000):
    diabetes_types = ["Type 1", "Type 2", "Gestational", "LADA"]
    data = []
    
    for _ in range(num_samples):
        dtype = random.choices(diabetes_types, weights=[0.1, 0.7, 0.15, 0.05])[0]
        
        # Demographics
        age = random.randint(5, 85) if dtype != "Gestational" else random.randint(18, 45)
        bmi = random.uniform(15, 45)
        
        # Clinical markers
        hba1c = random.uniform(5.5, 12.0)
        fasting_glucose = random.uniform(90, 250)
        
        # New markers
        insulin = random.uniform(2, 50) if dtype != "Type 1" else random.uniform(0, 5)
        blood_pressure_sys = random.randint(110, 160)
        
        # Adjust features based on type
        if dtype == "Type 1":
            age = random.randint(5, 30)
            bmi = random.uniform(15, 25)
            c_peptide = random.uniform(0.1, 0.5)
            insulin = random.uniform(0, 5)
        elif dtype == "Type 2":
            age = random.randint(40, 85)
            bmi = random.uniform(25, 45)
            c_peptide = random.uniform(1.1, 4.0)
            blood_pressure_sys = random.randint(130, 180) # Correlation with T2DM
        else:
            c_peptide = random.uniform(0.5, 2.0)
            
        # Clinical Notes (Synthetic)
        notes_templates = {
            "Type 1": [
                "Patient presents with sudden onset polyuria and polydipsia. Young age, low BMI. C-peptide low.",
                "Weight loss noted over 2 weeks. DKA risk assessed. Starting insulin pump therapy.",
                "Autoantibody positive results. Significant hyperglycemia in pediatric patient."
            ],
            "Type 2": [
                "Patient has long history of obesity and sedentary lifestyle. Hypertension present. HbA1c elevated.",
                "Signs of insulin resistance. Metformin prescribed. Counseling on diet and exercise provided.",
                "Gradual onset of symptoms. Slow healing wound on foot noted. Family history of T2DM."
            ],
            "Gestational": [
                "Routine screening at 24 weeks gestation shows glucose intolerance. No prior history of diabetes.",
                "Prenatal consult for GDM. Nutrition plan discussed to monitor fetal growth.",
                "Increased blood glucose detected during 2nd trimester. Monitoring required until delivery."
            ],
            "LADA": [
                "Mature patient initially diagnostic as Type 2 but not responding to oral meds. Autoantibody test pending.",
                "Slow progress of autoimmune beta cell destruction in adult patient. Insulin may be needed soon.",
                "Latent autoimmune diabetes suspected. Transitioning from metformin to basal insulin."
            ]
        }
        
        note = random.choice(notes_templates[dtype])
        
        data.append({
            "age": age,
            "bmi": bmi,
            "hba1c": hba1c,
            "fasting_glucose": fasting_glucose,
            "c_peptide": c_peptide,
            "insulin": insulin,
            "blood_pressure_sys": blood_pressure_sys,
            "clinical_note": note,
            "diabetes_type": dtype
        })
        
    return pd.DataFrame(data)

if __name__ == "__main__":
    df = generate_synthetic_data(100)
    df.to_csv("synthetic_ehr_data.csv", index=False)
    print("Generated 100 samples of synthetic EHR data.")
