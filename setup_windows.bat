@echo off
echo Creating Python 3.11 virtual environment...
py -3.11 -m venv .venv
call .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
echo.
echo Setup complete. Run: python src\evaluate_baselines.py
echo Or launch the app: python -m streamlit run app.py
pause
