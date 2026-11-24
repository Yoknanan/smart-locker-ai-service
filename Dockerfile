FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 service

WORKDIR /app
COPY requirements.txt .
# Match the pinned PyTorch versions with CPU-only Linux wheels.
RUN awk '/^(torch|torchvision)==/ {print $0 "+cpu"}' requirements.txt > /tmp/torch-requirements.txt \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        --no-deps -r /tmp/torch-requirements.txt \
    && pip install --no-cache-dir -r requirements.txt \
    && pip check

COPY --chown=service:service app app
RUN chown service:service /app
USER service
EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
