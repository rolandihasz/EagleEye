@echo off
echo Terminating Docker Desktop processes...
taskkill /F /IM "Docker Desktop.exe" /T >nul 2>&1
taskkill /F /IM "com.docker.backend.exe" /T >nul 2>&1

echo Shutting down Windows Subsystem for Linux (WSL)...
wsl --shutdown

echo.
echo Background environments cleared. System is ready.
timeout /t 3 >nul