FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app app
COPY demo demo
COPY seed.py .
ENV DATA_DIR=/data
RUN useradd --system app && mkdir /data && chown app /data
USER app
# One process: the background job and the audit chain assume a single writer.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
