FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

WORKDIR /app

RUN apt-get update \
    && apt-get install --no-install-recommends -y libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    torch==2.11.0

COPY requirements-docker.txt ./
RUN python -m pip install --no-cache-dir -r requirements-docker.txt

COPY app.py episodes.py llm.py organ.py render.py ./
COPY dataset/eval_dataset.py ./dataset/eval_dataset.py
COPY models/checkpoint/multimodal_classifier_final.pt ./models/checkpoint/multimodal_classifier_final.pt
COPY models/clinical_letter_nli.py models/multimodal_classifier.py ./models/

EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
