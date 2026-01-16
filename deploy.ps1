param(
    [Parameter(Position=0)]
    [ValidateSet("status", "v1", "v2", "rollback", "demo", "stop", "help")]
    [string]$Action = "help"
)

$API_V1_URL = "http://localhost:8000"
$API_V2_URL = "http://localhost:8001"

# Test data for predictions
$TestData = @{
    season = 1
    yr = 0
    holiday = 0
    weekday = 6
    workingday = 0
    weathersit = 1
    temp = 0.24
    atemp = 0.29
    hum = 0.81
    windspeed = 0.0
    hr = 10
    mnth = 1
} | ConvertTo-Json

function Write-Header($text) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Cyan
    Write-Host "  $text" -ForegroundColor Cyan
    Write-Host "========================================" -ForegroundColor Cyan
}

function Check-API($url, $name) {
    try {
        $response = Invoke-RestMethod -Uri "$url/health" -TimeoutSec 3
        Write-Host "[OK] $name is RUNNING" -ForegroundColor Green
        Write-Host "     Model Version: $($response.model_version)"
        Write-Host "     Model Type: $($response.model_type)"
        return $true
    } catch {
        Write-Host "[X] $name is DOWN" -ForegroundColor Red
        return $false
    }
}

function Make-Prediction($url, $name) {
    try {
        $response = Invoke-RestMethod -Uri "$url/predict" -Method Post -Body $TestData -ContentType "application/json" -TimeoutSec 5
        $pred = [math]::Round($response.prediction, 2)
        Write-Host "[>] $name Prediction: $pred bikes" -ForegroundColor Yellow
        return $response.prediction
    } catch {
        Write-Host "[X] Prediction failed for $name" -ForegroundColor Red
        return $null
    }
}

switch ($Action) {
    "status" {
        Write-Header "DEPLOYMENT STATUS"
        
        Write-Host ""
        Write-Host "[*] Docker Containers:" -ForegroundColor Yellow
        docker ps --format "table {{.Names}}`t{{.Status}}`t{{.Ports}}" | Select-String "bike"
        
        Write-Host ""
        Write-Host "[*] API Health Checks:" -ForegroundColor Yellow
        Write-Host ""
        Write-Host "--- API v1 (Baseline) ---"
        Check-API $API_V1_URL "API v1"
        
        Write-Host ""
        Write-Host "--- API v2 (Optuna) ---"
        Check-API $API_V2_URL "API v2"
    }
    
    "v1" {
        Write-Header "DEPLOYING API v1"
        
        Write-Host ""
        Write-Host "[*] Starting API v1..." -ForegroundColor Yellow
        docker-compose up -d api-v1
        
        Start-Sleep -Seconds 5
        Write-Host ""
        Write-Host "[*] Checking v1 status..."
        Check-API $API_V1_URL "API v1"
    }
    
    "v2" {
        Write-Header "DEPLOYING API v2 (Blue/Green)"
        
        Write-Host ""
        Write-Host "[*] Checking v1 status first..."
        $v1Running = Check-API $API_V1_URL "API v1"
        
        if (-not $v1Running) {
            Write-Host ""
            Write-Host "[!] v1 not running. Starting v1 first..." -ForegroundColor Yellow
            docker-compose up -d api-v1
            Start-Sleep -Seconds 5
        }
        
        Write-Host ""
        Write-Host "[*] Starting API v2 alongside v1..." -ForegroundColor Yellow
        
        $containerExists = docker ps -a --format "{{.Names}}" | Select-String "bike-api-v2"
        
        if ($containerExists) {
            Write-Host "    Container exists, starting..." -ForegroundColor Gray
            docker start bike-api-v2
        } else {
            Write-Host "    Creating new container..." -ForegroundColor Gray
            docker run -d --name bike-api-v2 -p 8001:8000 `
                -v "${PWD}/models:/app/models" `
                -v "${PWD}/data/processed:/app/data/processed" `
                -e MODEL_VERSION=v2 `
                -e MODEL_PATH=/app/models/model_optuna_best.pth `
                -e MODEL_TYPE=dense `
                project_bike_mlops-api-v1:latest
        }
        
        Start-Sleep -Seconds 5
        
        Write-Host ""
        Write-Host "[*] Both APIs should be running now:"
        Write-Host ""
        Write-Host "--- API v1 ---"
        Check-API $API_V1_URL "API v1"
        Write-Host ""
        Write-Host "--- API v2 ---"
        Check-API $API_V2_URL "API v2"
    }
    
    "rollback" {
        Write-Header "ROLLBACK TO v1"
        
        Write-Host ""
        Write-Host "[!] Stopping API v2..." -ForegroundColor Yellow
        docker stop bike-api-v2
        
        Start-Sleep -Seconds 2
        
        Write-Host ""
        Write-Host "[*] Rollback complete! Verifying..."
        Write-Host ""
        Write-Host "--- API v1 ---"
        Check-API $API_V1_URL "API v1"
        Write-Host ""
        Write-Host "--- API v2 ---"
        Check-API $API_V2_URL "API v2"
        
        Write-Host ""
        Write-Host "[OK] Traffic now goes only to v1" -ForegroundColor Green
    }
    
    "demo" {
        Write-Header "FULL DEPLOYMENT DEMO"
        
        Write-Host ""
        Write-Host "[STEP 1] Deploy API v1 (Baseline)" -ForegroundColor Magenta
        docker-compose up -d api-v1 2>$null
        Start-Sleep -Seconds 5
        Check-API $API_V1_URL "API v1"
        Make-Prediction $API_V1_URL "API v1"
        
        Read-Host "`nPress Enter to deploy v2..."
        
        Write-Host ""
        Write-Host "[STEP 2] Deploy API v2 (Blue/Green)" -ForegroundColor Magenta
        $containerExists = docker ps -a --format "{{.Names}}" | Select-String "bike-api-v2"
        if ($containerExists) {
            docker start bike-api-v2 2>$null
        } else {
            docker run -d --name bike-api-v2 -p 8001:8000 `
                -v "${PWD}/models:/app/models" `
                -v "${PWD}/data/processed:/app/data/processed" `
                -e MODEL_VERSION=v2 `
                -e MODEL_PATH=/app/models/model_optuna_best.pth `
                -e MODEL_TYPE=dense `
                project_bike_mlops-api-v1:latest 2>$null
        }
        Start-Sleep -Seconds 5
        Check-API $API_V2_URL "API v2"
        Make-Prediction $API_V2_URL "API v2"
        
        Read-Host "`nPress Enter to compare predictions..."
        
        Write-Host ""
        Write-Host "[STEP 3] Compare v1 vs v2" -ForegroundColor Magenta
        $v1Pred = Make-Prediction $API_V1_URL "API v1"
        $v2Pred = Make-Prediction $API_V2_URL "API v2"
        
        Write-Host ""
        Write-Host "+-------------------------------------+" -ForegroundColor White
        Write-Host "|  COMPARISON RESULTS                 |" -ForegroundColor White
        Write-Host "+-------------------------------------+" -ForegroundColor White
        Write-Host "|  v1 (Baseline):  $([string]::Format('{0,8:N2}', $v1Pred)) bikes   |" -ForegroundColor White
        Write-Host "|  v2 (Optuna):    $([string]::Format('{0,8:N2}', $v2Pred)) bikes   |" -ForegroundColor White
        Write-Host "+-------------------------------------+" -ForegroundColor White
        
        Read-Host "`nPress Enter to simulate ROLLBACK..."
        
        Write-Host ""
        Write-Host "[STEP 4] ROLLBACK (Stop v2)" -ForegroundColor Red
        docker stop bike-api-v2
        Start-Sleep -Seconds 2
        
        Write-Host ""
        Write-Host "--- After Rollback ---"
        Write-Host "API v1: " -NoNewline
        Check-API $API_V1_URL ""
        Write-Host "API v2: " -NoNewline
        Check-API $API_V2_URL ""
        
        Write-Host ""
        Write-Host "[OK] DEMO COMPLETE!" -ForegroundColor Green
        Write-Host "     v1 is serving all traffic after rollback" -ForegroundColor Green
    }
    
    "stop" {
        Write-Header "STOPPING ALL APIs"
        
        Write-Host ""
        Write-Host "[!] Stopping containers..." -ForegroundColor Yellow
        docker stop bike-api-v1 bike-api-v2 2>$null
        
        Write-Host "[OK] All APIs stopped" -ForegroundColor Green
    }
    
    "help" {
        Write-Header "DEPLOYMENT SCRIPT HELP"
        
        Write-Host ""
        Write-Host "Usage: .\deploy.ps1 <action>"
        Write-Host ""
        Write-Host "Actions:"
        Write-Host "  status    - Check status of all APIs"
        Write-Host "  v1        - Deploy API v1 (baseline model)"
        Write-Host "  v2        - Deploy API v2 alongside v1 (blue/green)"
        Write-Host "  rollback  - Stop v2, keep v1 running"
        Write-Host "  demo      - Interactive full demo"
        Write-Host "  stop      - Stop all APIs"
        Write-Host "  help      - Show this help"
        Write-Host ""
        Write-Host "Examples:"
        Write-Host "  .\deploy.ps1 status"
        Write-Host "  .\deploy.ps1 v1"
        Write-Host "  .\deploy.ps1 v2"
        Write-Host "  .\deploy.ps1 rollback"
        Write-Host "  .\deploy.ps1 demo"
        Write-Host ""
    }
}
