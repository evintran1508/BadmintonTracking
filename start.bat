@echo off
setlocal
echo ========================================================
echo  CourtVision - Badminton Tracking AI Studio
echo ========================================================

rem 1. Kiem tra va khoi dong FastAPI Backend (Port 8000)
netstat -ano | findstr ":8000" | findstr "LISTENING" >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo [OK] Backend da chay tai http://127.0.0.1:8000
) else (
    echo [..] Dang khoi dong Backend tai http://127.0.0.1:8000 ...
    start "Badminton Backend (Port 8000)" /B python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
)

rem 2. Kiem tra va khoi dong Frontend Studio (Port 3000)
netstat -ano | findstr ":3000" | findstr "LISTENING" >nul 2>&1
if %ERRORLEVEL% equ 0 (
    echo [OK] Frontend Studio da chay tai http://127.0.0.1:3000
) else (
    echo [..] Dang khoi dong Frontend Studio tai http://127.0.0.1:3000 ...
    start "Badminton Studio (Port 3000)" /B node --use-system-ca frontend/server.mjs
)

rem 3. Doi 1 giay va mo trinh duyet
timeout /t 1 /nobreak >nul 2>&1
echo [OK] He thong san sang! Dang mo trinh duyet...
start http://127.0.0.1:3000

echo ========================================================
echo  Truy cap: http://127.0.0.1:3000
echo ========================================================

