FROM pytorch/pytorch@sha256:2d29c6443d6b4797d1c6e8f2c27e4b6f0f0f8f0f0f0f0f0f0f0f0f0f0f0f0f0f

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/api/cards')" || exit 1

CMD ["uvicorn", "src.dashboard.app:app", "--host", "0.0.0.0", "--port", "8000", "--ws-max-size", "4096", "--no-proxy-headers"]
