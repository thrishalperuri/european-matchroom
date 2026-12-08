FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8000 MATCHROOM_STATE=/data/live
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
COPY src/data/requirements.txt src/data/requirements.txt
COPY src/models/requirements.txt src/models/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py gunicorn.conf.py seasons.json player_availability.json ./
COPY src ./src
COPY templates ./templates
COPY static ./static
COPY deploy/smoke.py deploy/smoke.py
RUN useradd --create-home matchroom && mkdir -p /data/live /app/instance /app/artifacts && chown -R matchroom:matchroom /data /app/instance /app/artifacts
USER matchroom
RUN python -m src.data.fetcher --init && python -m src.models.train && python -m src.models.simulate --seed 42
RUN gunicorn --check-config --config gunicorn.conf.py app:app && python deploy/smoke.py
EXPOSE 8000
CMD ["gunicorn", "--config", "gunicorn.conf.py", "app:app"]
