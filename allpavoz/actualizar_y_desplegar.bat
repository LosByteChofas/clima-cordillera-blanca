@echo off
rem AllpaVoz 3K - ARRASTRA un snapshot.json nuevo sobre este archivo: lo valida, lo copia y publica en Vercel.
cd /d "%~dp0"
echo.
if "%~1"=="" (
  echo   Arrastra el archivo snapshot.json ^(el que genera "python app\export_snapshot.py"^) encima de este archivo.
  echo.
  pause
  exit /b 1
)
python actualizar_pronostico.py "%~1"
if errorlevel 1 (
  echo.
  echo   No se publico nada: el archivo no paso la revision. Lee el mensaje de arriba.
  echo.
  pause
  exit /b 1
)
call desplegar.bat
