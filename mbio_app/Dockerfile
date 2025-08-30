FROM python:3.11-windowsservercore-ltsc2022
WORKDIR C:\app

RUN python -m pip install --upgrade pip setuptools wheel

COPY requirements.txt C:\app\requirements.txt
RUN pip install --prefer-binary --no-cache-dir -r requirements.txt

COPY . C:\app

EXPOSE 8501
ENTRYPOINT ["python", "-m", "streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
