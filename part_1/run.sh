docker-compose down -v

python3 download_dataset.py

docker-compose up -d
sleep 5

# Загрузка данных из датасета
docker exec hadoop-namenode bash -c 'hdfs dfs -mkdir -p /user/root/datasets'
docker exec hadoop-namenode bash -c 'hdfs dfs -put /datasets/poker_dataset.csv /user/root/datasets/'
docker exec hadoop-namenode bash -c 'hdfs dfs -ls /user/root/datasets/'
