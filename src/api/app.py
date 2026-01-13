"""
FastAPI application for bike sharing prediction - PyTorch version
Supports model versioning (v1, v2) and rollback
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
import torch
import torch.nn as nn
from pathlib import Path
import os
from typing import List
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Initialize FastAPI
app = FastAPI(
    title="Bike Sharing Prediction API",
    description="Predict bike rental demand with ML (PyTorch)",
    version="1.0.0"
)


# PyTorch Model Definitions
class DenseModel(nn.Module):
    """Dense network"""
    def __init__(self, input_dim, units=64, dropout=0.2):
        super(DenseModel, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, units),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(units, units // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(units // 2, 1)
        )
    
    def forward(self, x):
        return self.model(x)


class Conv1DModel(nn.Module):
    """Conv1D network"""
    def __init__(self, input_dim, filters=32):
        super(Conv1DModel, self).__init__()
        self.conv1 = nn.Conv1d(1, filters, 3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(filters, filters * 2, 3, padding=1)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(filters * 2, 32)
        self.fc2 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = x.unsqueeze(1)
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.gap(x).squeeze(-1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class LSTMModel(nn.Module):
    """LSTM network"""
    def __init__(self, input_dim, hidden_size=32):
        super(LSTMModel, self).__init__()
        self.lstm1 = nn.LSTM(1, hidden_size, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size // 2, batch_first=True)
        self.fc1 = nn.Linear(hidden_size // 2, 16)
        self.fc2 = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = x.unsqueeze(-1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# Global variables
model = None
scaler = None
feature_names = None
model_version = os.getenv("MODEL_VERSION", "v1")
model_path = os.getenv("MODEL_PATH", "models/model_dense.pth")
model_type = os.getenv("MODEL_TYPE", "dense")


class PredictionInput(BaseModel):
    """Input schema for prediction"""
    season: int = Field(..., ge=1, le=4, description="Season (1-4)")
    yr: int = Field(..., ge=0, le=1, description="Year (0=2011, 1=2012)")
    holiday: int = Field(..., ge=0, le=1, description="Is holiday")
    weekday: int = Field(..., ge=0, le=6, description="Day of week (0-6)")
    workingday: int = Field(..., ge=0, le=1, description="Is working day")
    weathersit: int = Field(..., ge=1, le=4, description="Weather (1-4)")
    temp: float = Field(..., ge=0, le=1, description="Normalized temperature")
    atemp: float = Field(..., ge=0, le=1, description="Normalized feeling temp")
    hum: float = Field(..., ge=0, le=1, description="Normalized humidity")
    windspeed: float = Field(..., ge=0, le=1, description="Normalized windspeed")
    hr: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    mnth: int = Field(..., ge=1, le=12, description="Month (1-12)")
    
    model_config = {
        "json_schema_extra": {
            "examples": [{
                "season": 1, "yr": 0, "holiday": 0, "weekday": 6,
                "workingday": 0, "weathersit": 1, "temp": 0.24,
                "atemp": 0.29, "hum": 0.81, "windspeed": 0.0,
                "hr": 10, "mnth": 1
            }]
        }
    }


class PredictionOutput(BaseModel):
    """Output schema for prediction"""
    prediction: float
    model_version: str


class BatchPredictionInput(BaseModel):
    """Batch prediction input"""
    samples: List[PredictionInput]


def infer_dense_architecture(state_dict):
    """Infer Dense model architecture from saved weights"""
    # Get units from first layer weight shape
    units = state_dict['model.0.weight'].shape[0]
    return units


@app.on_event("startup")
async def load_model():
    """Load model and scaler on startup"""
    global model, scaler, feature_names
    
    try:
        logger.info(f"Loading model from {model_path}")
        logger.info(f"Model type: {model_type}")
        
        # Load feature info
        feature_names = joblib.load('data/processed/feature_names.pkl')
        input_dim = len(feature_names)
        
        # Load state dict first to infer architecture
        state_dict = torch.load(model_path, map_location=device)
        
        # Create model architecture
        if model_type == 'dense':
            # Infer units from saved model
            units = infer_dense_architecture(state_dict)
            logger.info(f"Inferred architecture: units={units}")
            model = DenseModel(input_dim, units=units)
        elif model_type == 'conv':
            model = Conv1DModel(input_dim)
        elif model_type == 'lstm':
            model = LSTMModel(input_dim)
        else:
            units = infer_dense_architecture(state_dict)
            model = DenseModel(input_dim, units=units)
        
        # Load weights
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        
        logger.info("Loading scaler...")
        scaler = joblib.load('data/processed/scaler.pkl')
        
        logger.info(f"✅ Model {model_version} loaded successfully!")
        
    except Exception as e:
        logger.error(f"❌ Error loading model: {e}")
        raise


def preprocess_input(data: PredictionInput) -> np.ndarray:
    """Preprocess input data"""
    # Create cyclic features
    hour_sin = np.sin(2 * np.pi * data.hr / 24)
    hour_cos = np.cos(2 * np.pi * data.hr / 24)
    month_sin = np.sin(2 * np.pi * data.mnth / 12)
    month_cos = np.cos(2 * np.pi * data.mnth / 12)
    
    # Create feature array
    features = np.array([[
        data.season, data.yr, data.holiday, data.weekday, data.workingday,
        data.weathersit, data.temp, data.atemp, data.hum, data.windspeed,
        hour_sin, hour_cos, month_sin, month_cos
    ]], dtype=np.float32)
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    return features_scaled


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Bike Sharing Prediction API (PyTorch)",
        "version": model_version,
        "model_type": model_type,
        "device": str(device),
        "endpoints": ["/health", "/predict", "/batch-predict", "/model-info"]
    }


@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_version": model_version,
        "model_type": model_type,
        "model_loaded": model is not None,
        "device": str(device)
    }


@app.get("/model-info")
async def model_info():
    """Get model information"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    return {
        "version": model_version,
        "model_path": model_path,
        "model_type": model_type,
        "input_features": feature_names,
        "device": str(device),
        "parameters": sum(p.numel() for p in model.parameters())
    }


@app.post("/predict", response_model=PredictionOutput)
async def predict(data: PredictionInput):
    """Make a single prediction"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        # Preprocess
        features = preprocess_input(data)
        
        # Convert to tensor
        features_t = torch.FloatTensor(features).to(device)
        
        # Predict
        with torch.no_grad():
            prediction = model(features_t).cpu().numpy()[0][0]
        
        # Ensure non-negative
        prediction = max(0, float(prediction))
        
        logger.info(f"Prediction: {prediction:.2f}")
        
        return PredictionOutput(
            prediction=prediction,
            model_version=model_version
        )
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/batch-predict")
async def batch_predict(data: BatchPredictionInput):
    """Make batch predictions"""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    try:
        predictions = []
        
        for sample in data.samples:
            features = preprocess_input(sample)
            features_t = torch.FloatTensor(features).to(device)
            
            with torch.no_grad():
                pred = model(features_t).cpu().numpy()[0][0]
            
            pred = max(0, float(pred))
            predictions.append(pred)
        
        return {
            "predictions": predictions,
            "count": len(predictions),
            "model_version": model_version
        }
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)