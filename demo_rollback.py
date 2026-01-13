"""
Demo script: API v1 → v2 upgrade and rollback simulation
This script demonstrates model versioning with rollback capability.
"""
import requests
import time
import subprocess
import sys

API_V1_URL = "http://localhost:8000"
API_V2_URL = "http://localhost:8001"

# Test payload
TEST_DATA = {
    "season": 1,
    "yr": 0,
    "holiday": 0,
    "weekday": 6,
    "workingday": 0,
    "weathersit": 1,
    "temp": 0.24,
    "atemp": 0.29,
    "hum": 0.81,
    "windspeed": 0.0,
    "hr": 10,
    "mnth": 1
}


def print_header(text):
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def check_health(url, version):
    """Check API health"""
    try:
        resp = requests.get(f"{url}/health", timeout=5)
        if resp.status_code == 200:
            data = resp.json()
            print(f"✅ API {version} is healthy")
            print(f"   Model version: {data.get('model_version')}")
            print(f"   Model type: {data.get('model_type')}")
            return True
    except requests.exceptions.ConnectionError:
        print(f"❌ API {version} is not running")
    except Exception as e:
        print(f"❌ Error: {e}")
    return False


def make_prediction(url, version):
    """Make a prediction"""
    try:
        resp = requests.post(f"{url}/predict", json=TEST_DATA, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            print(f"✅ Prediction from {version}:")
            print(f"   Predicted bike rentals: {data['prediction']:.2f}")
            print(f"   Model version: {data['model_version']}")
            return data['prediction']
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
    return None


def wait_for_api(url, version, timeout=30):
    """Wait for API to be ready"""
    print(f"⏳ Waiting for API {version} to be ready...")
    for i in range(timeout):
        try:
            resp = requests.get(f"{url}/health", timeout=2)
            if resp.status_code == 200:
                print(f"✅ API {version} is ready!")
                return True
        except:
            pass
        time.sleep(1)
    print(f"❌ Timeout waiting for API {version}")
    return False


def run_demo():
    """Run the full v1 → v2 → rollback demo"""
    
    print_header("🚀 DEPLOYMENT DEMO: v1 → v2 → Rollback")
    print("""
    This demo shows:
    1. Deploy API v1 (baseline model)
    2. Test v1 predictions
    3. Deploy API v2 (optimized model) - Blue/Green style
    4. Test v2 predictions
    5. Compare v1 vs v2
    6. Simulate rollback to v1
    """)
    
    input("Press Enter to start the demo...")
    
    # ========================================
    # STEP 1: Check/Start API v1
    # ========================================
    print_header("STEP 1: Deploy API v1 (Baseline Model)")
    
    if not check_health(API_V1_URL, "v1"):
        print("\n📦 Starting API v1...")
        print("Run: docker-compose up -d api-v1")
        subprocess.run(["docker-compose", "up", "-d", "api-v1"], 
                      capture_output=True, cwd=".")
        wait_for_api(API_V1_URL, "v1")
    
    input("\nPress Enter to test v1...")
    
    # ========================================
    # STEP 2: Test v1
    # ========================================
    print_header("STEP 2: Test API v1 Predictions")
    
    check_health(API_V1_URL, "v1")
    v1_prediction = make_prediction(API_V1_URL, "v1")
    
    input("\nPress Enter to deploy v2...")
    
    # ========================================
    # STEP 3: Deploy v2 (Blue/Green)
    # ========================================
    print_header("STEP 3: Deploy API v2 (Optuna-optimized Model)")
    
    print("\n📦 Starting API v2 alongside v1 (Blue/Green deployment)...")
    print("Run: docker-compose --profile v2 up -d api-v2")
    subprocess.run(["docker-compose", "--profile", "v2", "up", "-d", "api-v2"], 
                  capture_output=True, cwd=".")
    wait_for_api(API_V2_URL, "v2")
    
    input("\nPress Enter to test v2...")
    
    # ========================================
    # STEP 4: Test v2
    # ========================================
    print_header("STEP 4: Test API v2 Predictions")
    
    check_health(API_V2_URL, "v2")
    v2_prediction = make_prediction(API_V2_URL, "v2")
    
    input("\nPress Enter to compare v1 vs v2...")
    
    # ========================================
    # STEP 5: Compare
    # ========================================
    print_header("STEP 5: Compare v1 vs v2")
    
    print(f"""
    ┌─────────────────────────────────────────────────┐
    │  Model Comparison                               │
    ├─────────────────────────────────────────────────┤
    │  API v1 (dense baseline):    {v1_prediction:>8.2f} bikes    │
    │  API v2 (optuna optimized):  {v2_prediction:>8.2f} bikes    │
    │  Difference:                 {abs(v2_prediction - v1_prediction) if v1_prediction and v2_prediction else 0:>8.2f} bikes    │
    └─────────────────────────────────────────────────┘
    """)
    
    print("Both APIs are running simultaneously (Blue/Green)")
    print("  - v1 on port 8000")
    print("  - v2 on port 8001")
    
    input("\nPress Enter to simulate ROLLBACK to v1...")
    
    # ========================================
    # STEP 6: Rollback
    # ========================================
    print_header("STEP 6: ROLLBACK - Stop v2, keep v1")
    
    print("\n⚠️  Simulating issue with v2 - Rolling back to v1...")
    print("Run: docker-compose stop api-v2")
    subprocess.run(["docker-compose", "stop", "api-v2"], 
                  capture_output=True, cwd=".")
    time.sleep(2)
    
    print("\n📊 Verifying rollback:")
    print("\nAPI v1 status:")
    check_health(API_V1_URL, "v1")
    
    print("\nAPI v2 status:")
    check_health(API_V2_URL, "v2")
    
    print("\n✅ Making prediction with rolled-back v1:")
    make_prediction(API_V1_URL, "v1")
    
    # ========================================
    # Summary
    # ========================================
    print_header("✅ DEMO COMPLETE")
    
    print("""
    Summary of deployment demo:
    
    1. ✅ Deployed API v1 (baseline dense model)
    2. ✅ Tested v1 predictions
    3. ✅ Deployed API v2 (Optuna-optimized model) - Blue/Green
    4. ✅ Tested v2 predictions  
    5. ✅ Compared v1 vs v2 predictions
    6. ✅ Rolled back to v1 (stopped v2)
    
    This demonstrates:
    - Model versioning (v1, v2)
    - Blue/Green deployment strategy
    - Zero-downtime rollback capability
    """)
    
    print("\nTo clean up:")
    print("  docker-compose down")


if __name__ == "__main__":
    run_demo()
