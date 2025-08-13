from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Optional
import joblib
import os
from sentence_transformers import SentenceTransformer
from ml_model import ServiceNowClassifier

# ===== CONFIG =====
MODEL_DIR = "./models"  # Path to saved models

# ===== Initialize FastAPI =====
app = FastAPI(title="ServiceNow Ticket Classifier API",
              description="Predicts primary category & subcategory for ServiceNow tickets",
              version="1.0")

# ===== Load Models =====
classifier = ServiceNowClassifier()
classifier.sentence_transformer = SentenceTransformer("./models/sentence_transformer")

classifier.primary_model = joblib.load(os.path.join(MODEL_DIR, "primary_model.pkl"))
classifier.subcategory_model = joblib.load(os.path.join(MODEL_DIR, "subcategory_model.pkl"))
classifier.primary_encoder = joblib.load(os.path.join(MODEL_DIR, "primary_encoder.pkl"))
classifier.subcategory_encoder = joblib.load(os.path.join(MODEL_DIR, "subcategory_encoder.pkl"))

print("Models loaded successfully for API!")

# ===== Request & Response Schemas =====
class Ticket(BaseModel):
    short_description: str
    description: Optional[str] = ""

class BatchRequest(BaseModel):
    tickets: List[Ticket]

# ===== API Endpoints =====
@app.get("/")
def root():
    return {"message": "ServiceNow Ticket Classifier API is running."}

@app.post("/predict")
def predict(ticket: Ticket):
    """Predict category & subcategory for a single ticket"""
    result = classifier.predict(ticket.short_description, ticket.description)
    return result

@app.post("/predict_batch")
def predict_batch(batch: BatchRequest):
    """Predict category & subcategory for multiple tickets"""
    tickets_data = [ticket.dict() for ticket in batch.tickets]
    results = classifier.predict_batch(tickets_data)
    return {"predictions": results}
