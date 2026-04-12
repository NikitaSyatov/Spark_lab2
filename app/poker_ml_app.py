#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import psutil
import logging
import argparse
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql.functions import col
from pyspark.sql.types import StructType, StructField, DoubleType
from pyspark.storagelevel import StorageLevel

logging.getLogger("py4j").setLevel(logging.ERROR)
logging.getLogger("org.apache.spark").setLevel(logging.ERROR)
logging.getLogger("org.apache.hadoop").setLevel(logging.ERROR)

def parse_args():
    parser = argparse.ArgumentParser(description="Poker Hand Classification with optional optimizations")
    parser.add_argument("--optimized", "-o", action="store_true", help="Enable optimizations: repartition, persist, adjusted shuffle partitions")
    return parser.parse_args()

def main():
    args = parse_args()
    optimized = args.optimized

    start_total = time.time()

    # Базовые настройки SparkSession
    builder = SparkSession.builder \
        .appName("PokerHandClassification") \
        .master("spark://spark-master:7077") \
        .config("spark.sql.adaptive.enabled", "true") \
        .config("spark.dynamicAllocation.enabled", "false") \
        .config("spark.executor.memory", "2g") \
        .config("spark.executor.cores", "3") \
        .config("spark.driver.memory", "2g")

    if optimized:
        # Оптимизированные настройки
        builder = builder \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
            .config("spark.sql.shuffle.partitions", "40")
        print("=== РЕЖИМ: ОПТИМИЗИРОВАННЫЙ ===")
    else:
        # Базовые настройки (без оптимизаций)
        builder = builder \
            .config("spark.sql.adaptive.coalescePartitions.enabled", "false") \
            .config("spark.sql.shuffle.partitions", "200")  # стандартное значение
        print("=== РЕЖИМ: БАЗОВЫЙ (без оптимизаций) ===")

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    # Схема данных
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

    print("=== Загрузка данных из HDFS ===")
    start_read = time.time()
    df = spark.read.csv("hdfs://namenode:9000/data/hdfs/poker_dataset.csv",
                        header=True, schema=schema)

    feature_cols = ["S1", "S2", "S3", "S4", "S5", "C1", "C2", "C3", "C4", "C5"]
    for c in feature_cols:
        df = df.withColumn(c, col(c).cast(DoubleType()))
    df = df.filter(col("target").isNotNull())

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    data = assembler.transform(df).select("features", "target")

    # Применяем оптимизации только если флаг установлен
    if optimized:
        print("=== Применяем оптимизации: repartition(40), persist(MEMORY_AND_DISK) ===")
        data = data.repartition(40)
        data.persist(StorageLevel.MEMORY_AND_DISK)
        row_count = data.count()  # принудительная загрузка
    else:
        row_count = data.count()

    print(f"Количество записей: {row_count}")
    print(f"Количество признаков: {len(feature_cols)}")
    read_time = time.time() - start_read

    # Разделение на train/test
    train, test = data.randomSplit([0.8, 0.2], seed=124141)

    if optimized:
        train.persist(StorageLevel.MEMORY_AND_DISK)
        test.persist(StorageLevel.MEMORY_AND_DISK)
        train_count = train.count()
        test_count = test.count()
    else:
        train_count = train.count()
        test_count = test.count()

    print(f"Train size: {train_count}, Test size: {test_count}")

    # Обучение модели
    print("=== Обучение Random Forest ===")
    rf = RandomForestClassifier(labelCol="target", featuresCol="features",
                                numTrees=60, maxDepth=12)
    start_train = time.time()
    model = rf.fit(train)
    train_time = time.time() - start_train

    # Оценка
    print("=== Оценка модели ===")
    predictions = model.transform(test)
    evaluator = MulticlassClassificationEvaluator(labelCol="target",
                                                   predictionCol="prediction",
                                                   metricName="accuracy")
    accuracy = evaluator.evaluate(predictions)
    print(f"Точность (accuracy): {accuracy:.4f}")

    # Метрики памяти
    mem = psutil.virtual_memory()
    print(f"Использование RAM на driver: {mem.used / (1024**3):.2f} GB / {mem.total / (1024**3):.2f} GB")
    print("=== Spark UI доступен по адресу: http://localhost:4040 ===")

    total_time = time.time() - start_total
    print(f"\n=== ИТОГИ ===")
    print(f"Режим: {'ОПТИМИЗИРОВАННЫЙ' if optimized else 'БАЗОВЫЙ'}")
    print(f"Время чтения данных: {read_time:.2f} сек")
    print(f"Время обучения: {train_time:.2f} сек")
    print(f"Общее время выполнения: {total_time:.2f} сек")
    print(f"Точность модели: {accuracy:.4f}")

    # Очистка кеша, если использовали
    if optimized:
        data.unpersist()
        train.unpersist()
        test.unpersist()

    spark.stop()

if __name__ == "__main__":
    main()