# Use an official Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Install FFmpeg and other system dependencies needed by pydub/audiorecorder
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Copy the requirements file into the container
COPY requirements.txt ./

# Install Python packages
# Upgrade pip first, then install requirements
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy the rest of your application code into the container
# This includes .py files and potentially your .json key file if handled this way
COPY . .

# Make port 8501 available (Streamlit default)
EXPOSE 8501

# Set environment variables for Streamlit
ENV STREAMLIT_SERVER_PORT=8501
ENV STREAMLIT_SERVER_HEADLESS=true

# Command to run Streamlit when the container starts
# Using python -m streamlit ensures it uses the container's python environment
CMD ["python", "-m", "streamlit", "run", "app.py"]