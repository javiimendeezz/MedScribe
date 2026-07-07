@echo off
title MedScribe - TFG

echo ==========================================
echo Iniciando MedScribe
echo ==========================================

set "APP_PATH=%~dp0app"
set "PORT=8080"
set "IIS_EXPRESS=C:\Program Files\IIS Express\iisexpress.exe"

echo Aplicacion: %APP_PATH%
echo Puerto: %PORT%

if not exist "%IIS_EXPRESS%" (
    echo ERROR: No se encontro IIS Express en:
    echo %IIS_EXPRESS%
    pause
    exit /b 1
)

if not exist "%APP_PATH%\Web.config" (
    echo ERROR: No se encontro Web.config en:
    echo %APP_PATH%
    pause
    exit /b 1
)

echo Arrancando IIS Express...
start "MedScribe IIS Express" "%IIS_EXPRESS%" /path:"%APP_PATH%" /port:%PORT%

timeout /t 3 > nul

echo Abriendo navegador...
start "" "http://localhost:%PORT%/Consulta/Start"

echo.
echo MedScribe iniciado.
echo Si quieres cerrar la aplicacion, cierra la ventana de IIS Express.
echo.

pause