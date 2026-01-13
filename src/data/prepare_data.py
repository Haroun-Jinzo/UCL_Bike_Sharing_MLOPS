"""
Complete data preparation: download + preprocess
Run this ONCE to set up all data
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from pathlib import Path
import joblib
import urllib.request
import zipfile
import os


def download_data():
    """Download UCI Bike Sharing dataset"""
    print("📥 Downloading data...")
    
    data_dir = Path("data/raw")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00275/Bike-Sharing-Dataset.zip"
    zip_path = data_dir / "bike.zip"
    
    urllib.request.urlretrieve(url, zip_path)
    
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_dir)
    
    os.remove(zip_path)
    print(f"✅ Data downloaded to {data_dir}")


def preprocess_data():
    """Preprocess and create train/test splits"""
    print("\n🔧 Preprocessing data...")
    
    # Load
    df = pd.read_csv('data/raw/hour.csv')
    print(f"Loaded {len(df)} samples")
    
    # Feature engineering
    df['hour_sin'] = np.sin(2 * np.pi * df['hr'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hr'] / 24)
    df['month_sin'] = np.sin(2 * np.pi * df['mnth'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['mnth'] / 12)
    
    # Select features
    feature_cols = [
        'season', 'yr', 'holiday', 'weekday', 'workingday',
        'weathersit', 'temp', 'atemp', 'hum', 'windspeed',
        'hour_sin', 'hour_cos', 'month_sin', 'month_cos'
    ]
    
    X = df[feature_cols].values.astype(np.float32)
    y = df['cnt'].values.astype(np.float32)
    
    # Time-based split (80/20)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save
    output_dir = Path('data/processed')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    np.save(output_dir / 'X_train.npy', X_train_scaled)
    np.save(output_dir / 'X_test.npy', X_test_scaled)
    np.save(output_dir / 'y_train.npy', y_train)
    np.save(output_dir / 'y_test.npy', y_test)
    joblib.dump(scaler, output_dir / 'scaler.pkl')
    joblib.dump(feature_cols, output_dir / 'feature_names.pkl')
    
    print(f"✅ Preprocessing complete!")
    print(f"   Train: {len(X_train)} samples")
    print(f"   Test: {len(X_test)} samples")
    print(f"   Features: {len(feature_cols)}")


if __name__ == "__main__":
    download_data()
    preprocess_data()
    print("\n✅ ALL DATA READY!")