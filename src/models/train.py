"""
Train models with MLflow tracking - PyTorch version
Supports: Dense, Conv1D, LSTM
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import mlflow
import mlflow.pytorch
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import argparse
from pathlib import Path


# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class DenseModel(nn.Module):
    """Simple Dense network (BASELINE)"""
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
    """1D Convolutional network for time series"""
    def __init__(self, input_dim, filters=32, kernel_size=3):
        super(Conv1DModel, self).__init__()
        self.conv1 = nn.Conv1d(1, filters, kernel_size, padding=kernel_size//2)
        self.pool = nn.MaxPool1d(2)
        self.conv2 = nn.Conv1d(filters, filters * 2, kernel_size, padding=kernel_size//2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(filters * 2, 32)
        self.fc2 = nn.Linear(32, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Reshape: (batch, features) -> (batch, 1, features)
        x = x.unsqueeze(1)
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.gap(x).squeeze(-1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class LSTMModel(nn.Module):
    """LSTM network for time series"""
    def __init__(self, input_dim, hidden_size=32):
        super(LSTMModel, self).__init__()
        self.lstm1 = nn.LSTM(1, hidden_size, batch_first=True)
        self.lstm2 = nn.LSTM(hidden_size, hidden_size // 2, batch_first=True)
        self.fc1 = nn.Linear(hidden_size // 2, 16)
        self.fc2 = nn.Linear(16, 1)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Reshape: (batch, features) -> (batch, features, 1)
        x = x.unsqueeze(-1)
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        x = x[:, -1, :]  # Take last output
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def load_data():
    """Load preprocessed data"""
    X_train = np.load('data/processed/X_train.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train.npy')
    y_test = np.load('data/processed/y_test.npy')
    return X_train, X_test, y_train, y_test


def train_model(model_type='dense', epochs=30, batch_size=32, learning_rate=0.001):
    """Train model with MLflow tracking"""
    
    # Load data
    X_train, X_test, y_train, y_test = load_data()
    input_dim = X_train.shape[1]
    
    # Convert to PyTorch tensors
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
    X_test_t = torch.FloatTensor(X_test).to(device)
    y_test_t = torch.FloatTensor(y_test).unsqueeze(1).to(device)
    
    # Create DataLoader
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Create validation split
    val_size = int(0.2 * len(X_train_t))
    train_size = len(X_train_t) - val_size
    X_val = X_train_t[train_size:]
    y_val = y_train_t[train_size:]
    X_train_t = X_train_t[:train_size]
    y_train_t = y_train_t[:train_size]
    
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Set experiment
    mlflow.set_experiment("bike-sharing-forecast")
    
    with mlflow.start_run(run_name=f"{model_type}_model"):
        
        # Log parameters
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("train_samples", len(X_train))
        mlflow.log_param("test_samples", len(X_test))
        mlflow.log_param("device", str(device))
        
        # Create model
        if model_type == 'dense':
            model = DenseModel(input_dim).to(device)
        elif model_type == 'conv':
            model = Conv1DModel(input_dim).to(device)
        elif model_type == 'lstm':
            model = LSTMModel(input_dim).to(device)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Loss and optimizer
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        print(f"\n🚀 Training {model_type.upper()} model...")
        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        
        # Training loop
        train_losses = []
        val_losses = []
        
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            train_losses.append(train_loss)
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_pred = model(X_val)
                val_loss = criterion(val_pred, y_val).item()
                val_losses.append(val_loss)
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] - Train Loss: {train_loss:.2f}, Val Loss: {val_loss:.2f}")
        
        # Final evaluation
        model.eval()
        with torch.no_grad():
            y_pred = model(X_test_t).cpu().numpy().flatten()
            y_test_np = y_test_t.cpu().numpy().flatten()
        
        rmse = np.sqrt(mean_squared_error(y_test_np, y_pred))
        mae = mean_absolute_error(y_test_np, y_pred)
        r2 = r2_score(y_test_np, y_pred)
        
        # Log metrics
        mlflow.log_metric("test_rmse", rmse)
        mlflow.log_metric("test_mae", mae)
        mlflow.log_metric("test_r2", r2)
        mlflow.log_metric("final_train_loss", train_losses[-1])
        mlflow.log_metric("final_val_loss", val_losses[-1])
        
        print(f"\n✅ Training complete!")
        print(f"   RMSE: {rmse:.2f}")
        print(f"   MAE: {mae:.2f}")
        print(f"   R²: {r2:.4f}")
        
        # Plot predictions
        plt.figure(figsize=(12, 4))
        n_samples = 500
        plt.plot(y_test_np[:n_samples], label='Actual', alpha=0.7, linewidth=2)
        plt.plot(y_pred[:n_samples], label='Predicted', alpha=0.7, linewidth=2)
        plt.title(f'{model_type.upper()} Model: Predictions vs Actual')
        plt.xlabel('Sample')
        plt.ylabel('Bike Count')
        plt.legend()
        plt.tight_layout()
        plt.savefig('predictions.png', dpi=100)
        mlflow.log_artifact('predictions.png')
        plt.close()
        
        # Plot training history
        plt.figure(figsize=(12, 4))
        plt.plot(train_losses, label='Train Loss')
        plt.plot(val_losses, label='Val Loss')
        plt.title(f'{model_type.upper()} Model: Training History')
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.legend()
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=100)
        mlflow.log_artifact('training_history.png')
        plt.close()
        
        # Save model
        models_dir = Path('models')
        models_dir.mkdir(exist_ok=True)
        model_path = models_dir / f'model_{model_type}.pth'
        torch.save(model.state_dict(), model_path)
        mlflow.log_artifact(str(model_path))
        mlflow.pytorch.log_model(model, "model")
        
        print(f"✅ Model and artifacts logged to MLflow")
        
        return model, rmse, mae, r2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='dense', choices=['dense', 'conv', 'lstm'])
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=0.001)
    args = parser.parse_args()
    
    train_model(
        model_type=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr
    )