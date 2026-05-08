# ============================================================
#   House Price Prediction API
#   Framework : FastAPI + Uvicorn
#   Model     : Linear Regression (loaded from pickle)
# ============================================================

import pickle
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────────────────────
# STEP 1 : Load the saved model from pickle
# ─────────────────────────────────────────────────────────────
try:
    with open("house_model.pkl", "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded from house_model.pkl")
except FileNotFoundError:
    raise RuntimeError("❌ house_model.pkl not found. Run train_and_save.py first.")


# ─────────────────────────────────────────────────────────────
# STEP 2 : Create the FastAPI app
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="House Price Prediction API",
    description="Predict house prices using a trained Linear Regression model.",
    version="1.0.0",
)

# Allow requests from the browser (frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],        # allow all origins (fine for local dev)
    allow_methods=["*"],
    allow_headers=["*"],
)
#This is the change after Render Deployment

# ─────────────────────────────────────────────────────────────
# STEP 3 : Define the Input schema using Pydantic
#          Pydantic automatically validates incoming data types
# ─────────────────────────────────────────────────────────────
class HouseInput(BaseModel):
    area_sqft: float = Field(..., gt=0,   description="Area of the house in square feet")
    bedrooms:  int   = Field(..., ge=1, le=10, description="Number of bedrooms")
    age_years: float = Field(..., ge=0,   description="Age of the house in years")

    # Example shown in the interactive API docs (/docs)
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "area_sqft": 2000,
                    "bedrooms": 3,
                    "age_years": 10
                }
            ]
        }
    }


# ─────────────────────────────────────────────────────────────
# STEP 4 : Define the Output schema
# ─────────────────────────────────────────────────────────────
class PredictionOutput(BaseModel):
    predicted_price: float
    currency: str
    input_received: HouseInput


# ─────────────────────────────────────────────────────────────
# STEP 5 : API Routes / Endpoints
# ─────────────────────────────────────────────────────────────

# ── GET /  →  Serve the frontend UI ──────────────────────
@app.get("/", tags=["Frontend"])
def serve_frontend():
    return FileResponse("index.html")


# ── GET /health  →  Health check ─────────────────────────
@app.get("/health", tags=["Health"])
def health():
    return {
        "status": "running",
        "message": "House Price Prediction API is live",
        "docs": "Visit /docs for interactive API documentation"
    }


# ── GET /model-info  →  Model details ────────────────────
@app.get("/model-info", tags=["Model"])
def model_info():
    """Returns the coefficients and intercept the model learned."""
    return {
        "model_type"   : "Linear Regression",
        "features"     : ["area_sqft", "bedrooms", "age_years"],
        "coefficients" : {
            "area_sqft" : round(model.coef_[0], 4),
            "bedrooms"  : round(model.coef_[1], 4),
            "age_years" : round(model.coef_[2], 4),
        },
        "intercept"    : round(model.intercept_, 4),
    }


# ── POST /predict  →  Main prediction endpoint ───────────
@app.post("/predict", response_model=PredictionOutput, tags=["Prediction"])
def predict(house: HouseInput):
    """
    Send house details and get the predicted price back.

    - **area_sqft**: Area in square feet (must be > 0)
    - **bedrooms**: Number of bedrooms (1–10)
    - **age_years**: Age of the house in years (≥ 0)
    """
    try:
        # Build a DataFrame the model understands
        input_df = pd.DataFrame(
            [[house.area_sqft, house.bedrooms, house.age_years]],
            columns=["Area_sqft", "Bedrooms", "Age_years"]
        )

        # Run prediction
        price = model.predict(input_df)[0]

        if price < 0:
            raise HTTPException(
                status_code=422,
                detail="Prediction resulted in a negative price. Check your inputs."
            )

        return PredictionOutput(
            predicted_price=round(float(price), 2),
            currency="USD",
            input_received=house,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ─────────────────────────────────────────────────────────────
# STEP 6 : Run with Uvicorn
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "app:app",          # module_name:fastapi_instance
        host="0.0.0.0",     # accessible on all network interfaces
        port=8000,          # default FastAPI port
        reload=True         # auto-restarts on code changes (dev mode)
    )
