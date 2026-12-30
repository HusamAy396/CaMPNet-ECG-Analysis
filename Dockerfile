FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt
COPY campnet/ campnet/
COPY serving/ serving/
# Mount or copy your trained model + stats:  outputs/campnet/best.pt and data/processed/stats.json
COPY outputs/campnet/best.pt outputs/campnet/best.pt
COPY data/processed/stats.json data/processed/stats.json
ENV MODEL_CKPT=/app/outputs/campnet/best.pt FEEDBACK_DB=/app/serving/feedback.db
EXPOSE 8000
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
