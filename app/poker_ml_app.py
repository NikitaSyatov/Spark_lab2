#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import psutil
import logging
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql.functions import col
from pyspark.sql.types import StructType, StructField, IntegerType, DoubleType

# Настройка логирования Spark (убираем WARN и FATAL)
logging.getLogger("py4j").setLevel(logging.ERROR)
logging.getLogger("org.apache.spark").setLevel(logging.ERROR)
logging.getLogger("org.apache.hadoop").setLevel(logging.ERROR)

def main():
    start_total = time.time()

    # 1. Создаём SparkSession с подключением к YARN
    spark = SparkSession.builder \
        .appName("PokerHandClassification") \
        .master("spark://spark-master:7077") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
        .config("spark.dynamicAllocation.enabled", "false") \
        .config("spark.executor.memory", "2g") \
        .config("spark.executor.cores", "1") \
        .config("spark.driver.memory", "2g") \
        .config("spark.sql.shuffle.partitions", "10") \
        .getOrCreate()
    # Отключаем лишние логи внутри Spark (на уровне log4j)
    spark.sparkContext.setLogLevel("ERROR")

    schema = StructType([
        StructField("S1", DoubleType(), True),
        StructField("S2", DoubleType(), True),
        StructField("S3", DoubleType(), True),
        StructField("S4", DoubleType(), True),
        StructField("S5", DoubleType(), True),
        StructField("C1", DoubleType(), True),
        StructField("C2", DoubleType(), True),
        StructField("C3", DoubleType(), True),
        StructField("C4", DoubleType(), True),
        StructField("C5", DoubleType(), True),
        StructField("target", DoubleType(), True)
    ])

    # 2. Загрузка данных из HDFS
    print("=== Загрузка данных из HDFS ===")
    start_read = time.time()
    df = spark.read.csv("hdfs://namenode:9000/data/hdfs/poker_dataset.csv",
                        header=True, schema=schema)
    # Переименуем целевую переменную (в датасете она называется "target")
    print(f"Количество записей: {df.count()}")
    print(f"Количество признаков: {len(df.columns)}")
    read_time = time.time() - start_read

    # 3. Подготовка признаков: все числовые колонки (S1..S5, C1..C5) – уже числа
    feature_cols = ["S1", "S2", "S3", "S4", "S5", "C1", "C2", "C3", "C4", "C5"]
    for c in feature_cols:
        df = df.withColumn(c, col(c).cast(DoubleType()))
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    df = df.filter(col("target").isNotNull())
    data = assembler.transform(df).select("features", "target")
    
    data.cache()
    
    # 4. Разделение на train/test
    train, test = data.randomSplit([0.8, 0.2], seed=124141)
    print(f"Train size: {train.count()}, Test size: {test.count()}")

    # 5. Обучение модели
    print("=== Обучение Random Forest ===")
    rf = RandomForestClassifier(labelCol="target", featuresCol="features", numTrees=60, maxDepth=12)
    start_train = time.time()
    model = rf.fit(train)
    train_time = time.time() - start_train

    # 6. Оценка на тестовой выборке
    print("=== Оценка модели ===")
    predictions = model.transform(test)
    evaluator = MulticlassClassificationEvaluator(labelCol="target", predictionCol="prediction", metricName="accuracy")
    accuracy = evaluator.evaluate(predictions)
    print(f"Точность (accuracy): {accuracy:.4f}")

    # 7. Сбор метрик использования памяти (на driver)
    mem = psutil.virtual_memory()
    print(f"Использование RAM на driver: {mem.used / (1024**3):.2f} GB / {mem.total / (1024**3):.2f} GB")

    # 8. Информация о jobs и stages из Spark UI (доступно по порту 4040)
    print("=== Spark UI доступен по адресу: http://localhost:4040 ===")

    # Логируем ключевые моменты
    total_time = time.time() - start_total
    print(f"\n=== ИТОГИ ===")
    print(f"Время чтения данных: {read_time:.2f} сек")
    print(f"Время обучения: {train_time:.2f} сек")
    print(f"Общее время выполнения: {total_time:.2f} сек")
    print(f"Точность модели: {accuracy:.4f}")

    spark.stop()

if __name__ == "__main__":
    main()