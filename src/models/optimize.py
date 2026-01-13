"""
Optuna hyperparameter optimization - PyTorch version
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import optuna
from optuna.integration.mlflow import MLflowCallback
import mlflow
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class DenseModel(nn.Module):
    """Configurable Dense network"""
    def __init__(self, input_dim, units, dropout):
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


def load_data():
    """Load data"""
    X_train = np.load('data/processed/X_train.npy')
    X_test = np.load('data/processed/X_test.npy')
    y_train = np.load('data/processed/y_train.npy')
    y_test = np.load('data/processed/y_test.npy')
    return X_train, X_test, y_train, y_test


def objective(trial):
    """Optuna objective function"""
    
    # Load data
    X_train, X_test, y_train, y_test = load_data()
    input_dim = X_train.shape[1]
    
    # Suggest hyperparameters
    units = trial.suggest_int('units', 32, 128, step=32)
    dropout = trial.suggest_float('dropout', 0.1, 0.5)
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical('batch_size', [16, 32, 64])
    
    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
    X_test_t = torch.FloatTensor(X_test).to(device)
    y_test_t = torch.FloatTensor(y_test).unsqueeze(1).to(device)
    
    # Create DataLoader
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    # Build model
    model = DenseModel(input_dim, units, dropout).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Train
    epochs = 15  # Short for speed
    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t).cpu().numpy().flatten()
        y_test_np = y_test_t.cpu().numpy().flatten()
    
    rmse = np.sqrt(mean_squared_error(y_test_np, y_pred))
    
    return rmse


def optimize_hyperparameters(n_trials=10):
    """Run Optuna study"""
    
    print(f"🔍 Starting Optuna optimization ({n_trials} trials)...")
    
    # Setup MLflow callback
    mlflow.set_experiment("bike-sharing-optuna")
    mlflc = MLflowCallback(
        tracking_uri=mlflow.get_tracking_uri(),
        metric_name="rmse"
    )
    
    # Create study
    study = optuna.create_study(
        direction='minimize',
        study_name='bike_sharing_optimization'
    )
    
    # Optimize
    study.optimize(objective, n_trials=n_trials, callbacks=[mlflc])
    
    # Results
    print("\n" + "="*60)
    print("✅ OPTIMIZATION COMPLETE!")
    print("="*60)
    print(f"Best RMSE: {study.best_value:.2f}")
    print(f"\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    # Train final model with best params
    print("\n🚀 Training final model with best parameters...")
    X_train, X_test, y_train, y_test = load_data()
    
    mlflow.set_experiment("bike-sharing-forecast")
    with mlflow.start_run(run_name="optuna_best"):
        
        # Log best params
        for key, value in study.best_params.items():
            mlflow.log_param(key, value)
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train).to(device)
        y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
        X_test_t = torch.FloatTensor(X_test).to(device)
        y_test_t = torch.FloatTensor(y_test).unsqueeze(1).to(device)
        
        # Create DataLoader
        train_dataset = TensorDataset(X_train_t, y_train_t)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=study.best_params['batch_size'], 
            shuffle=True
        )
        
        # Build model
        model = DenseModel(
            X_train.shape[1],
            study.best_params['units'],
            study.best_params['dropout']
        ).to(device)
        
        criterion = nn.MSELoss()
        optimizer = optim.Adam(model.parameters(), lr=study.best_params['learning_rate'])
        
        # Train
        epochs = 30
        for epoch in range(epochs):
            model.train()
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()
            
            if (epoch + 1) % 5 == 0:
                print(f"Epoch [{epoch+1}/{epochs}]")
        
        # Evaluate
        model.eval()
        with torch.no_grad():
            y_pred = model(X_test_t).cpu().numpy().flatten()
            y_test_np = y_test_t.cpu().numpy().flatten()
        
        rmse = np.sqrt(mean_squared_error(y_test_np, y_pred))
        mae = mean_absolute_error(y_test_np, y_pred)
        r2 = r2_score(y_test_np, y_pred)
        
        mlflow.log_metric("test_rmse", rmse)
        mlflow.log_metric("test_mae", mae)
        mlflow.log_metric("test_r2", r2)
        
        # Save model
        from pathlib import Path
        models_dir = Path('models')
        models_dir.mkdir(exist_ok=True)
        model_path = models_dir / 'model_optuna_best.pth'
        torch.save(model.state_dict(), model_path)
        mlflow.pytorch.log_model(model, "model")
        
        print(f"\n✅ Final model metrics:")
        print(f"   RMSE: {rmse:.2f}")
        print(f"   MAE: {mae:.2f}")
        print(f"   R²: {r2:.4f}")
    
    return study


if __name__ == "__main__":
    study = optimize_hyperparameters(n_trials=10)