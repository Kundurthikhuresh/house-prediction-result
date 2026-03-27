from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import joblib
import numpy as np
import os

app = FastAPI(title="House Price Prediction")

templates = Jinja2Templates(directory="app/templates")

MODEL_PATH = "app/model.pkl"

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError("Model file not found. Please run train_model.py first.")

model = joblib.load(MODEL_PATH)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "prediction": None
    })


@app.post("/predict", response_class=HTMLResponse)
async def predict(
    request: Request,
    area: float = Form(...),
    bedrooms: int = Form(...),
    bathrooms: int = Form(...),
    stories: int = Form(...),
    parking: int = Form(...)
):
    features = np.array([[area, bedrooms, bathrooms, stories, parking]])
    predicted_price = model.predict(features)[0]

    return templates.TemplateResponse("index.html", {
        "request": request,
        "prediction": f"₹ {predicted_price:,.2f}"
    })


@app.get("/api/predict")
async def api_predict(
    area: float,
    bedrooms: int,
    bathrooms: int,
    stories: int,
    parking: int
):
    features = np.array([[area, bedrooms, bathrooms, stories, parking]])
    predicted_price = model.predict(features)[0]

    return {
        "predicted_price": round(float(predicted_price), 2)
    }