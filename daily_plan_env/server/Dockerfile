FROM python:3.11-slim

WORKDIR /app

# Copy package files
COPY daily_plan_env/ ./daily_plan_env/
COPY daily_plan_env/server/requirements.txt ./requirements.txt

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Expose port
EXPOSE 8000

# Environment variables
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=6 \
	CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=2)" || exit 1

# Run the FastAPI server
CMD ["uvicorn", "daily_plan_env.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
