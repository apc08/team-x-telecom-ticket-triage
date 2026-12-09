# Демо на GPU: docker run --gpus all. Веса классификатора и NER скачиваются до сборки (demo/README.md),
# модели Hugging Face скачиваются при первом запуске в том /hf.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/hf GRADIO_SERVER_NAME=0.0.0.0
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .

WORKDIR /app/demo
EXPOSE 7860
CMD ["python", "app.py"]
