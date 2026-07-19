# Use a minimal Python 3.11 base image.
FROM python:3.11-slim

WORKDIR /app

# Copy dependencies separately to leverage Docker layer caching.
COPY requirements.txt .

COPY app.py .
COPY music_genre_cnn.h5 .
COPY scaler.joblib .

# Install application dependencies without retaining pip's package cache.
RUN pip install --no-cache-dir --upgrade pip -r requirements.txt

# Streamlit's default application port.
EXPOSE 8501

CMD ["streamlit", "run", "app.py"]