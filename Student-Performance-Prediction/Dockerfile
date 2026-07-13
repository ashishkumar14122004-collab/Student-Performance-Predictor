# ── Stage 1: Base image ───────────────────────────────────────────────────────
# Use the slim variant to keep the image size small while still having pip
# and all standard Python tools available.
FROM python:3.11-slim

# Prevent Python from writing .pyc files to disk (keeps image clean)
ENV PYTHONDONTWRITEBYTECODE=1

# Ensure stdout/stderr are unbuffered so logs appear in real time in Docker
ENV PYTHONUNBUFFERED=1

# Set the working directory inside the container
WORKDIR /app

# ── Stage 2: Install dependencies ─────────────────────────────────────────────
# Copy requirements first to leverage Docker layer caching.
# If requirements.txt hasn't changed, Docker reuses the cached layer and
# skips the expensive `pip install` step on subsequent builds.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ── Stage 3: Copy application code ────────────────────────────────────────────
# Copy everything else after installing dependencies so code changes
# don't invalidate the dependency cache layer.
COPY . .

# Install the `src` package in editable mode so imports resolve correctly
RUN pip install --no-cache-dir -e .

# ── Stage 4: Expose port and define entrypoint ────────────────────────────────
EXPOSE 5000

# Run the Flask application
# Use python directly for simplicity; swap for gunicorn in production:
#   CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "app:application"]
CMD ["python", "app.py"]
