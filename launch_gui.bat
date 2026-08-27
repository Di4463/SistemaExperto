@echo off
title ML Studio - Clasificador y Sistema Experto
echo ========================================================
echo   ML STUDIO & SISTEMA EXPERTO (ID3 / K-NN / GROQ)
echo   Interfaz Grafica Moderna con CustomTkinter
echo ========================================================
echo.

if exist "venv\Scripts\activate.bat" (
    echo [OK] Activando entorno virtual venv...
    call venv\Scripts\activate.bat
    python gui_ml_expert_system.py
) else (
    echo [INFO] Ejecutando con Python del sistema...
    python gui_ml_expert_system.py
)

pause
