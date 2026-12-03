@echo off
echo Installing required dependencies...
py -m pip install flask ultralytics opencv-python pandas geopy pyyaml --trusted-host pypi.org --trusted-host pypi.python.org --trusted-host files.pythonhosted.org
echo.
echo Starting Solar Panel Detection System...
py app.py
pause
