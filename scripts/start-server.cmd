@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
set "SERVER=llama-server.exe"
if exist "build\bin\llama-server.exe" set "SERVER=build\bin\llama-server.exe"
"%SERVER%" --host 127.0.0.1 --port 18080 --models-preset "configs\models.ini" --models-max 1 --models-autoload --sleep-idle-seconds 900 --timeout 3600
exit /b %errorlevel%
