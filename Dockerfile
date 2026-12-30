FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
# The CPU build of torch is much smaller. The next command sees that the version is already installed.
RUN pip install --no-cache-dir torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt
COPY src ./src

RUN useradd --create-home app
USER app

EXPOSE 8000
CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "8000"]
