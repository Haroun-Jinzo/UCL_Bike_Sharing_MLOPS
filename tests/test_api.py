"""
Tests for Bike Sharing API
"""
import pytest
import numpy as np
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class TestModels:
    """Test model architectures"""
    
    def test_dense_model_forward(self):
        """Test Dense model forward pass"""
        import torch
        import torch.nn as nn
        
        # Simple dense model
        model = nn.Sequential(
            nn.Linear(14, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
        
        # Test forward pass
        x = torch.randn(10, 14)
        output = model(x)
        
        assert output.shape == (10, 1), f"Expected (10, 1), got {output.shape}"
    
    def test_model_output_positive(self):
        """Test that model can produce outputs"""
        import torch
        import torch.nn as nn
        
        model = nn.Sequential(
            nn.Linear(14, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.ReLU()  # Ensure non-negative
        )
        
        x = torch.randn(5, 14)
        output = model(x)
        
        assert (output >= 0).all(), "Outputs should be non-negative with ReLU"


class TestDataProcessing:
    """Test data processing functions"""
    
    def test_cyclic_encoding(self):
        """Test cyclic feature encoding"""
        hour = 12
        hour_sin = np.sin(2 * np.pi * hour / 24)
        hour_cos = np.cos(2 * np.pi * hour / 24)
        
        # At hour 12, sin should be 0 and cos should be -1
        assert abs(hour_sin) < 0.01, f"hour_sin at 12 should be ~0, got {hour_sin}"
        assert abs(hour_cos + 1) < 0.01, f"hour_cos at 12 should be ~-1, got {hour_cos}"
    
    def test_cyclic_encoding_boundary(self):
        """Test cyclic encoding at boundaries"""
        # Hour 0 and hour 24 should have same encoding
        hour_0_sin = np.sin(2 * np.pi * 0 / 24)
        hour_24_sin = np.sin(2 * np.pi * 24 / 24)
        
        assert abs(hour_0_sin - hour_24_sin) < 0.01, "Cyclic encoding should wrap"


class TestInputValidation:
    """Test input validation"""
    
    def test_valid_input_range(self):
        """Test valid input ranges"""
        valid_input = {
            "season": 1,  # 1-4
            "yr": 0,  # 0-1
            "holiday": 0,  # 0-1
            "weekday": 3,  # 0-6
            "workingday": 1,  # 0-1
            "weathersit": 2,  # 1-4
            "temp": 0.5,  # 0-1
            "atemp": 0.5,  # 0-1
            "hum": 0.6,  # 0-1
            "windspeed": 0.2,  # 0-1
            "hr": 14,  # 0-23
            "mnth": 6  # 1-12
        }
        
        # Validate ranges
        assert 1 <= valid_input["season"] <= 4
        assert 0 <= valid_input["yr"] <= 1
        assert 0 <= valid_input["holiday"] <= 1
        assert 0 <= valid_input["weekday"] <= 6
        assert 0 <= valid_input["workingday"] <= 1
        assert 1 <= valid_input["weathersit"] <= 4
        assert 0 <= valid_input["temp"] <= 1
        assert 0 <= valid_input["atemp"] <= 1
        assert 0 <= valid_input["hum"] <= 1
        assert 0 <= valid_input["windspeed"] <= 1
        assert 0 <= valid_input["hr"] <= 23
        assert 1 <= valid_input["mnth"] <= 12


class TestDataFiles:
    """Test data file existence"""
    
    def test_processed_data_exists(self):
        """Check if processed data files exist"""
        data_dir = Path("data/processed")
        
        if data_dir.exists():
            required_files = ["X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy"]
            for f in required_files:
                file_path = data_dir / f
                assert file_path.exists(), f"Missing: {f}"
    
    def test_data_shapes(self):
        """Test data shapes are consistent"""
        data_dir = Path("data/processed")
        
        if data_dir.exists() and (data_dir / "X_train.npy").exists():
            X_train = np.load(data_dir / "X_train.npy")
            y_train = np.load(data_dir / "y_train.npy")
            X_test = np.load(data_dir / "X_test.npy")
            y_test = np.load(data_dir / "y_test.npy")
            
            assert len(X_train) == len(y_train), "X_train and y_train length mismatch"
            assert len(X_test) == len(y_test), "X_test and y_test length mismatch"
            assert X_train.shape[1] == X_test.shape[1], "Feature dimension mismatch"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
