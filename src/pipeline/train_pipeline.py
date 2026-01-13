"""
ZenML Pipeline: Data → Train → Evaluate → Export - PyTorch version
Compatible with ZenML 0.56.4 - Fixed artifact handling
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
from datetime import datetime
from zenml import pipeline, step
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from typing import Tuple, Dict
from zenml.client import Client


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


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


@step
def load_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load preprocessed data"""
    print("📂 Loading data...")
    X_train = np.load('data/processed/X_train.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train.npy')
    y_test = np.load('data/processed/y_test.npy')
    print(f"✅ Loaded: Train={len(X_train)}, Test={len(X_test)}")
    return X_train, X_test, y_train, y_test


@step
def train_model_step(
    X_train: np.ndarray,
    y_train: np.ndarray,
    model_type: str,
    epochs: int,
    batch_size: int
) -> str:
    """Train model and return model path"""
    print(f"🚀 Training {model_type} model...")
    
    input_dim = X_train.shape[1]
    
    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
    
    # DataLoader
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Create model
    if model_type == 'dense':
        model = DenseModel(input_dim).to(device)
    elif model_type == 'conv':
        model = Conv1DModel(input_dim).to(device)
    elif model_type == 'lstm':
        model = LSTMModel(input_dim).to(device)
    else:
        model = DenseModel(input_dim).to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Train
    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
        
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch [{epoch+1}/{epochs}]")
    
    # Save model
    output_dir = Path('models')
    output_dir.mkdir(exist_ok=True)
    model_path = output_dir / f'zenml_model_{model_type}.pth'
    torch.save(model.state_dict(), model_path)
    
    print(f"✅ Model trained and saved")
    return str(model_path)


@step
def evaluate_model_step(
    model_path: str,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_type: str
) -> Dict[str, float]:
    """Evaluate model performance"""
    print("📊 Evaluating model...")
    
    input_dim = X_test.shape[1]
    
    # Load model
    if model_type == 'dense':
        model = DenseModel(input_dim)
    elif model_type == 'conv':
        model = Conv1DModel(input_dim)
    elif model_type == 'lstm':
        model = LSTMModel(input_dim)
    else:
        model = DenseModel(input_dim)
    
    model.load_state_dict(torch.load(model_path))
    model.to(device)
    model.eval()
    
    X_test_t = torch.FloatTensor(X_test).to(device)
    
    with torch.no_grad():
        y_pred = model(X_test_t).cpu().numpy().flatten()
    
    metrics = {
        'rmse': float(np.sqrt(mean_squared_error(y_test, y_pred))),
        'mae': float(mean_absolute_error(y_test, y_pred)),
        'r2': float(r2_score(y_test, y_pred))
    }
    
    print(f"✅ Metrics: RMSE={metrics['rmse']:.2f}, MAE={metrics['mae']:.2f}, R²={metrics['r2']:.4f}")
    return metrics


@step
def log_results(model_path: str, metrics: Dict[str, float], model_type: str) -> None:
    """Log final results"""
    print(f"\n{'='*60}")
    print(f"📋 PIPELINE RESULTS - {model_type.upper()}")
    print(f"{'='*60}")
    print(f"Model: {model_path}")
    print(f"RMSE: {metrics['rmse']:.2f}")
    print(f"MAE: {metrics['mae']:.2f}")
    print(f"R²: {metrics['r2']:.4f}")
    print(f"{'='*60}\n")


@pipeline
def training_pipeline(
    model_type: str = 'dense',
    epochs: int = 20,
    batch_size: int = 32
):
    """Complete training pipeline"""
    # Execute steps in sequence
    data_outputs = load_data()
    
    # Unpack explicitly
    X_train = data_outputs[0]
    X_test = data_outputs[1]
    y_train = data_outputs[2]
    y_test = data_outputs[3]
    
    # Train
    model_path = train_model_step(
        X_train=X_train,
        y_train=y_train,
        model_type=model_type,
        epochs=epochs,
        batch_size=batch_size
    )
    
    # Evaluate
    metrics = evaluate_model_step(
        model_path=model_path,
        X_test=X_test,
        y_test=y_test,
        model_type=model_type
    )
    
    # Log
    log_results(
        model_path=model_path,
        metrics=metrics,
        model_type=model_type
    )


if __name__ == "__main__":
    print("\n" + "="*70)
    print("🔄 ZENML PIPELINE EXECUTION")
    print("="*70 + "\n")
    
    # Configuration runs
    configs = [
        {'model_type': 'dense', 'epochs': 15, 'batch_size': 32},
        {'model_type': 'conv', 'epochs': 15, 'batch_size': 32},
        {'model_type': 'lstm', 'epochs': 15, 'batch_size': 32},
    ]
    
    for i, config in enumerate(configs, 1):
        print(f"\n{'='*70}")
        print(f"Pipeline Run {i}/3: {config['model_type'].upper()}")
        print(f"{'='*70}\n")
        
        # Create pipeline instance with config - unique run name with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pipeline_run = training_pipeline.with_options(
            enable_cache=False,
            run_name=f"run_{config['model_type']}_{timestamp}"
        )
        
        # Execute
        pipeline_run(**config)
    
    print("\n" + "="*70)
    print("✅ ALL ZENML PIPELINES COMPLETE!")
    print("="*70)
    print("\nView ZenML dashboard: zenml up")