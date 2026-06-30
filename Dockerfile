FROM python:3.10-slim

WORKDIR /app

COPY . /app

# upgrade pip first
RUN pip install --upgrade pip

# install torch separately (important!)
RUN pip install --default-timeout=200 torch torchvision --index-url https://download.pytorch.org/whl/cpu

# install remaining packages
RUN pip install --default-timeout=200 fastapi uvicorn python-multipart pillow mlflow numpy

EXPOSE 8000

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]