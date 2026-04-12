#!/bin/bash

DATANODES=1
OPTIMIZED=""

usage() {
    echo "Usage: $0 [--datanodes N] [--optimized] [--help]"
    echo "  --datanodes N   Number of DataNode containers to start (1 or 3, default: 1)"
    echo "  --optimized, -o Enable Spark optimizations (repartition, persist, etc.)"
    echo "  --help          Show this help"
    exit 0
}

while [[ $# -gt 0 ]]; do
    case $1 in
        --datanodes)
            DATANODES="$2"
            shift 2
            ;;
        --optimized|-o)
            OPTIMIZED="--optimized"
            shift
            ;;
        --help)
            usage
            ;;
        *)
            echo "Unknown option: $1"
            usage
            ;;
    esac
done

if ! [[ "$DATANODES" =~ ^[1-3]$ ]]; then
    echo "Error: Поддерживается 1 или 3 датаноды"
    exit 1
fi

# 1. Остановка и очистка
docker-compose down -v --remove-orphans
docker container stop $(docker container ls -q --filter name="datanode") 2>/dev/null || true
docker container rm $(docker container ls -aq --filter name="datanode") 2>/dev/null || true
docker volume rm hadoop_namenode hadoop_datanode1 hadoop_datanode2 hadoop_datanode3 2>/dev/null || true

# 2. Скачивание датасета
if [ ! -f "datasets/poker_dataset.csv" ]; then
    echo "Файл датасета не найден, скачиваем..."
    python3 download_dataset.py
else
    echo "Файл датасета уже существует, пропускаем загрузку."
fi

# 3. Запуск кластера
docker-compose --profile "${DATANODES}-datanode" up -d

sleep 5

echo "Ожидание готовности NameNode..."
until docker exec namenode hdfs dfsadmin -safemode get 2>/dev/null | grep -q "Safe mode is OFF"; do
    sleep 3
done
echo "NameNode готов."

# 4. Ожидание регистрации DataNode (до 60 секунд)
echo "Ожидание регистрации DataNode в NameNode..."
for i in {1..30}; do
    live_datanodes=$(docker exec namenode hdfs dfsadmin -report 2>/dev/null | grep "Live datanodes" | grep -oE '[0-9]+')
    if [ "$live_datanodes" -ge $DATANODES ] 2>/dev/null; then
        echo "DataNode зарегистрирован (найдено $live_datanodes)."
        break
    fi
    echo "Попытка $i: DataNode ещё не готов, ждём 2 секунды..."
    sleep 2
done

# Дополнительная проверка: ждём выхода из Safe Mode
echo "Ожидание выхода NameNode из безопасного режима..."
docker exec namenode hdfs dfsadmin -safemode wait

# 5. Загрузка файла в HDFS
echo "Создание директории и загрузка файла в HDFS..."
docker exec namenode bash -c "hdfs dfs -mkdir -p /data/hdfs"
docker exec namenode bash -c "hdfs dfs -put -f /data/datasets/poker_dataset.csv /data/hdfs/"

# 6. Запуск Spark-приложения с возможной передачей флага оптимизации
echo "Запуск Spark-приложения (оптимизация: ${OPTIMIZED:-выкл})..."
docker exec spark-master /spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --deploy-mode client \
  --conf spark.driver.host=spark-master \
  --conf spark.driver.bindAddress=0.0.0.0 \
  /app/poker_ml_app.py $OPTIMIZED