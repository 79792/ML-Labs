# Optional. Build from repo root:  docker build -f lab10/Dockerfile -t fmnist-api .
FROM python:3.11-slim
WORKDIR /srv
COPY lab10/requirements-ci.txt .
RUN pip install --no-cache-dir -r requirements-ci.txt
COPY lab10 lab10
EXPOSE 8000
CMD ["uvicorn", "lab10.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
