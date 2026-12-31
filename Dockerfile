FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY backend/requirements-subnet.txt /app/requirements-subnet.txt
RUN pip install --no-cache-dir -r /app/requirements-subnet.txt
COPY backend /app
EXPOSE 8080
CMD ["python", "-m", "miner_ours", "--public", "--port", "8080"]
