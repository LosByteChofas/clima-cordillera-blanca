@echo off
rem AllpaVoz 3K - publicar en Vercel con doble clic (sin acentos a proposito: asi se ve bien en cualquier Windows)
cd /d "%~dp0"
echo.
echo   AllpaVoz 3K - publicar en Vercel
echo   --------------------------------
where npx.cmd >nul 2>nul
if errorlevel 1 (
  echo   No encuentro Node.js. Instalalo desde https://nodejs.org ^(boton verde LTS^), cierra esta ventana y abre este archivo otra vez.
  echo.
  pause
  exit /b 1
)
if not exist ".vercel\project.json" (
  echo   Nota: esta carpeta aun no esta enlazada a tu proyecto de Vercel.
  echo   Si Vercel pregunta, responde: Set up and deploy = Y, scope = tu cuenta, link to existing project = Y, nombre = allpavoz
  echo.
)
echo   Publicando... ^(puede tardar 1 minuto^). Si pide iniciar sesion, abre el enlace que aparece y vuelve aqui.
echo.
call npx.cmd vercel --prod --yes
if errorlevel 1 (
  echo.
  echo   Algo fallo. Copia el mensaje de arriba y pegalo en el chat.
  echo.
  pause
  exit /b 1
)
echo.
echo   Listo. Comprueba que funciona abriendo:  https://allpavoz.vercel.app/api/health
echo   Debe decir "status":"ok" y mostrar el modelo y la fecha del pronostico.
echo.
pause
