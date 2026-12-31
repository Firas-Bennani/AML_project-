FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY detector detector
COPY models models
COPY investigator investigator
COPY evals evals
COPY service.py mcp_server.py mcp_check.py ./
USER nobody
CMD ["uvicorn", "service:app", "--host", "0.0.0.0", "--port", "8001"]
