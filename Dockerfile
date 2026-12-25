# Small official Python image; same Python minor version as the laptop.
FROM python:3.12-slim

# No .pyc files, show logs immediately, hide TensorFlow's information messages.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

# Dependencies first: this slow layer is reused while requirements.txt is unchanged.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# A normal user, so the app does not run as root.
RUN useradd --create-home --uid 1000 appuser

# Only what the running app needs. Code changes most often, so it comes late.
COPY models/ models/
COPY reports/results.json reports/results.json
COPY src/ src/
COPY app/ app/

USER appuser
EXPOSE 8501

# python:slim has no curl, so use Python to call the health endpoint.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=3)"

# 0.0.0.0 makes the server reachable from outside the container.
CMD ["streamlit", "run", "app/streamlit_app.py", \
     "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
