@echo off
setlocal
rem Experimental build. Both installed models can be selected inside the GUI.
powershell.exe -NoProfile -File "%~dp0scripts\run_joint_candidate.ps1" %*
if errorlevel 1 (
    echo Forklift could not start. Check the error above.
    pause
    exit /b 1
)
