FROM apache/spark-py:latest

USER root
RUN apt-get update && apt-get install -y python3-pip && \
    pip install psutil && \
    apt-get clean

WORKDIR /app
COPY poker_ml_app.py /app/
COPY requirements.txt /app/

RUN if [ -f requirements.txt ]; then pip install -r requirements.txt; fi

USER 1001
CMD ["spark-submit", "--master", "yarn", "--deploy-mode", "client", "/app/poker_ml_app.py"]