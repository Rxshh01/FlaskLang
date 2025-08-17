FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY requirements.txt /app/
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py /app/

# Copy your Llama model in at build or mount at runtime
# COPY models/ /models
# ENV LLAMA_MODEL=/models/Meta-Llama-3-Instruct.Q4_K_M.gguf

EXPOSE 8000
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8000", "app:app"]
