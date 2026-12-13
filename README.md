# Milvus consistency benchmark

Java benchmark of search latency (P50/P99) and stale-read percentage of Milvus for all of the consistency levels.

For each consistency level:

1. Drop and recreate collection `bench_consistency`.
2. Warm-up: 10 insert + search pairs.
3. 150 iterations: the writer client inserts 1 row, and then the reader client immediately does a filtered search `id == <new id>`. We only time the search.

## Requirements

- Java 25
- Docker
- Maven

## Local (Milvus standalone in docker)

Start Milvus (v3.0.5 standalone + etcd + MinIO):

```bash
docker compose up -d
```
Check that Milvus is healthy (can take ~90 s):

Run the benchmark:

```bash
./mvnw compile exec:java -Dexec.mainClass=be.personal.milvus.MilvusBenchmarkApplication
```

Stop Milvus:

```bash
docker compose down -v
```

## Cloud (Zilliz)

Make an account on Zilliz cloud and put the properties in a config.properties file in resources

```properties
zilliz.uri=YOUR_URI
zilliz.token=YOUR_TOKEN
```

`config.properties` is in `.gitignore`. Never commit it.

Run:

```bash
./mvnw compile exec:java -Dexec.mainClass=be.personal.milvus.MilvusBenchmarkApplication -Dexec.args="zilliz_cloud"
```

