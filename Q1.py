from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib, os, json

# IMPORT USER SYSTEM
from file2_user_system import get_current_user, users_db

app = FastAPI(title="FastAPI ML Example - Linear Regression (Protected)")

MODELS_DIR = "models"
MODELS_INFO_FILE = os.path.join(MODELS_DIR, "models_info.json")
os.makedirs(MODELS_DIR, exist_ok=True)
models_info: Dict[str, Any] = {}


# ---------------- HELPERS ----------------

def load_models_info():
    global models_info
    if os.path.exists(MODELS_INFO_FILE):
        with open(MODELS_INFO_FILE, "r") as f:
            try:
                models_info = json.load(f)
            except:
                models_info = {}


def save_models_info():
    with open(MODELS_INFO_FILE, "w") as f:
        json.dump(models_info, f, indent=4)


load_models_info()


def require_tokens(username: str, needed: int):
    """Checks and deducts tokens."""
    if users_db[username]["tokens"] < needed:
        raise HTTPException(status_code=402, detail="Not enough tokens")
    users_db[username]["tokens"] -= needed


# ---------------- RESPONSE MODELS ----------------

class TrainResponse(BaseModel):
    status: str
    features: List[str]
    label: str


class PredictResponse(BaseModel):
    prediction: float


# ---------------- ENDPOINTS ----------------

@app.post("/train", response_model=TrainResponse)
async def train(
    file: UploadFile = File(...),
    model_name: str = Form(...),
    features: str = Form(...),
    label: str = Form(...),
    model_params: Optional[str] = Form(None),
    username: str = Depends(get_current_user)
):
    # token cost: 1
    require_tokens(username, 1)

    df = pd.read_csv(file.file)

    try:
        features_list = json.loads(features)
    except:
        raise HTTPException(400, "Features must be JSON list")

    params = json.loads(model_params) if model_params else {}

    try:
        model = LinearRegression(**params).fit(df[features_list], df[label])
    except Exception as e:
        raise HTTPException(400, f"Training error: {e}")

    model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
    joblib.dump(model, model_path)

    models_info[model_name] = {
        "features": features_list,
        "label": label,
        "params": params,
        "path": model_path
    }

    save_models_info()

    return {"status": "model trained", "features": features_list, "label": label}


@app.post("/predict/{model_name}", response_model=PredictResponse)
async def predict(
    model_name: str,
    payload: Dict[str, Any],
    username: str = Depends(get_current_user)
):
    # token cost: 5
    require_tokens(username, 5)

    if model_name not in models_info:
        raise HTTPException(404, "Model not found")

    info = models_info[model_name]

    missing = [f for f in info["features"] if f not in payload]
    if missing:
        raise HTTPException(400, f"Missing features: {missing}")

    model = joblib.load(info["path"])

    X = [[payload[f] for f in info["features"]]]

    pred = model.predict(X)[0]

    return {"prediction": float(pred)}


@app.get("/models")
def list_models(username: str = Depends(get_current_user)):
    # token cost: 1
    require_tokens(username, 1)

    return models_info