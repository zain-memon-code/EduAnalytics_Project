from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np

app = FastAPI(title="EduAnalytics Predictive System")

# Task 1 me jo calculate kiye the (w1=1.30, w2=0.80)
W1 = 1.30
W2 = 0.80

class StudentData(BaseModel):
    time_studied: float
    cgpa: float

@app.post("/predict")
def predict_student(data: StudentData):
    # Vectorized Math Engine
    z = (W1 * data.time_studied) + W2
    probability = 1 / (1 + np.exp(-z))
    
    # Threshold
    status = "At Risk of Failing" if probability < 0.5 else "Safe (Pass)"
    
    return {
        "Student_Stats": {"Hours": data.time_studied, "CGPA": data.cgpa},
        "Success_Probability": round(probability, 2),
        "Alert_Status": status
    }