# Root Dockerfile - delegates to daily_plan_env/server/Dockerfile logic
FROM python:3.11-slim

WORKDIR /app

COPY . .

RUN pip install --no-cache-dir fastapi "uvicorn[standard]" pydantic httpx websockets python-multipart

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "daily_plan_env.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
