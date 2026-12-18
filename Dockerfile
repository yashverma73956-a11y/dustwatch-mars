FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /opt/dustwatch
COPY requirements-app.txt ./requirements-app.txt
RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-app.txt

COPY app ./app
EXPOSE 10000

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
