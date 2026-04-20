import pandas as pd
import numpy as np
import os

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

class DiabetesClassifier:
    def __init__(self):
        self.tabular_model = None
        self.label_encoder = None
        self.nlp_pipeline = None
        self.initialized = False

    def train_tabular(self, df):
        if not SKLEARN_AVAILABLE:
            print("Sklearn not available. Skipping tabular training.")
            return

        X = df[['age', 'bmi', 'hba1c', 'fasting_glucose', 'c_peptide', 'insulin', 'blood_pressure_sys']]
        self.label_encoder = LabelEncoder()
        y = self.label_encoder.fit_transform(df['diabetes_type'])
        
        self.tabular_model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.tabular_model.fit(X, y)
        self.initialized = True
        
    def predict(self, patient_data):
        # Tabular Prediction (Rule-based Fallback if sklearn is not available or model not trained)
        if not self.initialized or self.tabular_model is None:
            tab_type = self._rule_based_tabular(patient_data)
            tab_probs = { "Type 1": 0.25, "Type 2": 0.25, "Gestational": 0.25, "LADA": 0.25 }
            tab_probs[tab_type] = 0.6
        else:
            X_test = pd.DataFrame([{
                'age': patient_data['age'],
                'bmi': patient_data['bmi'],
                'hba1c': patient_data['hba1c'],
                'fasting_glucose': patient_data['fasting_glucose'],
                'c_peptide': patient_data['c_peptide'],
                'insulin': patient_data['insulin'],
                'blood_pressure_sys': patient_data['blood_pressure_sys']
            }])
            tab_probs_vec = self.tabular_model.predict_proba(X_test)[0]
            tab_probs = { label: tab_probs_vec[i] for i, label in enumerate(self.label_encoder.classes_) }

        # Note Prediction (NLP logic)
        clinical_note = patient_data['clinical_note'].lower()
        note_probs = self._analyze_note(clinical_note)
        
        # Ensemble (Simple average)
        ensemble_probs = {}
        for label in ["Type 1", "Type 2", "Gestational", "LADA"]:
            tp = tab_probs.get(label, 0)
            np_val = note_probs.get(label, 0)
            ensemble_probs[label] = (tp + np_val) / 2
            
        # Normalize
        total = sum(ensemble_probs.values())
        if total == 0:
            final_probs = {k: 0.25 for k in ensemble_probs.keys()}
        else:
            final_probs = {k: float(v) / total for k, v in ensemble_probs.items()}
        
        final_type = max(final_probs, key=lambda k: final_probs[k])
        
        return {
            "prediction": final_type,
            "confidence": final_probs[final_type],
            "breakdown": final_probs
        }

    def _rule_based_tabular(self, data):
        if data['bmi'] < 25 and data['age'] < 30 and data['c_peptide'] < 0.6:
            return "Type 1"
        if data['bmi'] > 27 and data['age'] > 35:
            return "Type 2"
        return "Type 2"

    def _analyze_note(self, note):
        scores = {"Type 1": 0.2, "Type 2": 0.2, "Gestational": 0.2, "LADA": 0.2}
        if "insulin pump" in note or "polyuria" in note or "sudden" in note:
            scores["Type 1"] += 0.4
        if "obesity" in note or "metformin" in note or "resistance" in note:
            scores["Type 2"] += 0.4
        if "gestation" in note or "prenatal" in note or "trimester" in note:
            scores["Gestational"] += 0.4
        if "autoimmune" in note or "latent" in note or "adult" in note and "insulin" in note:
            scores["LADA"] += 0.4
        
        total = sum(scores.values())
        return {k: v/total for k, v in scores.items()}

classifier = DiabetesClassifier()

classifier = DiabetesClassifier()
