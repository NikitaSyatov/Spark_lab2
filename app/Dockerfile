# Используем официальный образ как основу
FROM bde2020/spark-master:3.0.0-hadoop3.2

USER root

RUN apk add python3 python3-dev py3-pip gcc musl-dev linux-headers
RUN pip3 install psutil numpy pyspark

# RUN chown -R spark:spark /opt
# RUN chown -R spark:spark /app
# USER spark
# RUN chmod 777 /tmp
