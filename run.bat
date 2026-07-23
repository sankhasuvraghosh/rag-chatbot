@echo off
:: ─────────────────────────────────────────────────────────────────────────────
:: RAG Chatbot — Windows Startup Script (No Anaconda needed)
:: Uses plain Python venv
:: ─────────────────────────────────────────────────────────────────────────────

SET BACKEND_PORT=8000
SET FRONTEND_PORT=8501
SET OLLAMA_MODEL=mistral
SET VENV_DIR=venv

title RAG Chatbot Launcher

cls
echo.
echo  ==========================================
echo   RAG Chatbot ^| Local ^| No API Keys
echo  ==========================================
echo.

:: ── Create logs directory ─────────────────────────────────────────────────────
if not exist "logs" mkdir logs

:: ── Check Python ──────────────────────────────────────────────────────────────
echo [CHECK] Looking for Python...
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python not found.
    echo         Install from https://python.org/downloads
    echo         Make sure to check "Add Python to PATH" during install.
    pause
    exit /b 1
)
for /f "tokens=*" %%i in ('python --version') do echo [OK] Found %%i
echo.

:: ── Create venv if it doesn't exist ──────────────────────────────────────────
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [SETUP] Creating virtual environment...
    python -m venv %VENV_DIR%
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [OK] Virtual environment created.
    echo.

    echo [SETUP] Installing dependencies from requirements.txt...
    echo         This may take 5-10 minutes on first run...
    call %VENV_DIR%\Scripts\activate.bat
    pip install --upgrade pip --quiet
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to install dependencies.
        pause
        exit /b 1
    )
    echo [OK] Dependencies installed.
) else (
    echo [OK] Virtual environment found.
    call %VENV_DIR%\Scripts\activate.bat
)
echo.

:: ── Start Ollama ──────────────────────────────────────────────────────────────
echo [1/3] Checking Ollama...
where ollama >nul 2>&1
if %errorlevel% neq 0 (
    echo [WARN] Ollama not installed — app will use HuggingFace Flan-T5 fallback.
    echo        To install Ollama: https://ollama.com/download
) else (
    echo [OK] Ollama found. Starting server...
    start "Ollama Server" /min cmd /c "ollama serve > logs\ollama.log 2>&1"
    timeout /t 3 /nobreak >nul
    echo [OK] Pulling %OLLAMA_MODEL% model if needed...
    start /wait "" ollama pull %OLLAMA_MODEL%
    echo [OK] Ollama ready.
)
echo.

:: ── Start FastAPI backend ─────────────────────────────────────────────────────
echo [2/3] Starting FastAPI backend on port %BACKEND_PORT%...
start "RAG Backend" cmd /k "call %VENV_DIR%\Scripts\activate.bat && uvicorn backend.main:app --host 0.0.0.0 --port %BACKEND_PORT% --reload"
echo [OK] Backend window opened.
timeout /t 6 /nobreak >nul
echo.

:: ── Start Streamlit frontend ──────────────────────────────────────────────────
echo [3/3] Starting Streamlit frontend on port %FRONTEND_PORT%...
start "RAG Frontend" cmd /k "call %VENV_DIR%\Scripts\activate.bat && streamlit run frontend/app.py --server.port %FRONTEND_PORT%"
echo [OK] Frontend window opened.
timeout /t 5 /nobreak >nul
echo.

:: ── Open browser ──────────────────────────────────────────────────────────────
echo Opening browser...
start http://localhost:%FRONTEND_PORT%

echo.
echo  ==========================================
echo   All services running!
echo  ==========================================
echo.
echo   App  (Streamlit) → http://localhost:%FRONTEND_PORT%
echo   API  (FastAPI)   → http://localhost:%BACKEND_PORT%
echo   Docs (Swagger)   → http://localhost:%BACKEND_PORT%/docs
echo.
echo   Two windows are open:
echo     "RAG Backend"  → FastAPI logs
echo     "RAG Frontend" → Streamlit logs
echo.
echo   Close those windows to stop the services.
echo  ==========================================
echo.
pause