# Use Ubuntu 22.04 as the base image
FROM ubuntu:22.04

# Avoid interactive prompts during apt operations
ENV DEBIAN_FRONTEND=noninteractive

# Install Python 3 and pip
RUN apt-get update && \
    apt-get install -y python3 python3-pip && \
    rm -rf /var/lib/apt/lists/*

# Set the working directory inside the container
WORKDIR /app

# Copy the entire project into the container
COPY . /app

# Make dummy model executable
RUN chmod +x dummy_model

# Install Python dependencies defined in requirements.txt
RUN pip3 install --no-cache-dir -r requirements.txt

# Default command runs the calibration script
ENTRYPOINT ["python3", "calibrate.py"]
