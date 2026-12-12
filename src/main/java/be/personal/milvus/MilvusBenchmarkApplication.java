package be.personal.milvus;

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import io.milvus.v2.client.ConnectConfig;
import io.milvus.v2.client.MilvusClientV2;
import io.milvus.v2.common.ConsistencyLevel;
import io.milvus.v2.common.DataType;
import io.milvus.v2.common.IndexParam;
import io.milvus.v2.service.collection.request.AddFieldReq;
import io.milvus.v2.service.collection.request.CreateCollectionReq;
import io.milvus.v2.service.collection.request.DropCollectionReq;
import io.milvus.v2.service.collection.request.HasCollectionReq;
import io.milvus.v2.service.vector.request.InsertReq;
import io.milvus.v2.service.vector.request.SearchReq;
import io.milvus.v2.service.vector.request.data.FloatVec;
import io.milvus.v2.service.vector.response.SearchResp;

import java.io.IOException;
import java.io.InputStream;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.*;

public class MilvusBenchmarkApplication {

    private static final String COLLECTION = "bench_consistency";
    private static final float[] SAMPLE_VEC = new float[]{0.1f, 0.2f, 0.3f, 0.4f};
    private static final Gson GSON = new Gson();
    private static final String CSV_HEADER = "level,iteration,insert_ms,search_ms,stale";
    private static final int WARM_UP_CYCLES = 10;
    private static Properties props;

    static {
        loadProperties();
    }

    static void main(String[] args) throws InterruptedException, IOException {
        Platform milvus = args.length > 0 ? Platform.ZILLIZ_CLOUD : Platform.DOCKER;

        String uri;
        String token;

        switch (milvus) {
            case DOCKER -> {
                uri = "http://localhost:19530";
                token = "root:Milvus";

            }
            case ZILLIZ_CLOUD -> {
                uri = props.getProperty("zilliz.uri");
                token = props.getProperty("zilliz.token");

            }
            default -> throw new IllegalStateException("Unexpected value: " + milvus);
        }

        ConnectConfig cfg = ConnectConfig.builder()
                .uri(uri)
                .token(token)
                .build();

        MilvusClientV2 writerClient = new MilvusClientV2(cfg);
        MilvusClientV2 readerClient = new MilvusClientV2(cfg);

        int iterations = 150;
        List<ConsistencyLevel> levels = List.of(
                ConsistencyLevel.STRONG,
                ConsistencyLevel.SESSION,
                ConsistencyLevel.BOUNDED,
                ConsistencyLevel.EVENTUALLY
        );

        System.out.printf("%-12s | %-10s | %-10s | %-10s%n", "Level", "p50 (ms)", "p99 (ms)", "Stale (%)");
        System.out.println("---------------------------------------------------");

        List<String> csvRows = new ArrayList<>();
        csvRows.add(CSV_HEADER);

        for (ConsistencyLevel level : levels) {
            resetCollection(writerClient, readerClient);

            // warm-up
            for (int w = 1; w <= WARM_UP_CYCLES; w++) {
                insertRow(writerClient, w);
                searchById(readerClient, w, level);
            }

            double[] latencies = new double[iterations];
            int staleReads = 0;

            // schrijf en zoek direct
            for (int i = 0; i < iterations; i++) {
                long id = 100 + i;

                long tIns = System.nanoTime();
                insertRow(writerClient, id);
                long t0 = System.nanoTime();
                boolean found = searchById(readerClient, id, level);

                double insertMs = deltaInMs(tIns, t0);
                latencies[i] = deltaInMs(t0, System.nanoTime());

                boolean isStale = !found;

                if (isStale) staleReads++;

                csvRows.add(String.format(Locale.ROOT, "%s,%d,%.3f,%.3f,%d", level, i, insertMs, latencies[i], isStale ? 1 : 0));
            }

            Arrays.sort(latencies);
            double stalePct = (staleReads * 100.0) / iterations;

            System.out.printf("%-12s | %10.2f | %10.2f | %9.1f%%%n",
                    level,
                    latencies[iterations / 2],
                    latencies[(int) (iterations * 0.99)],
                    stalePct);
        }

        writeToCsv(csvRows, milvus);

        writerClient.close();
        readerClient.close();
    }

    private static void resetCollection(MilvusClientV2 writer, MilvusClientV2 reader) throws InterruptedException {
        if (writer.hasCollection(HasCollectionReq.builder().collectionName(COLLECTION).build())) {
            writer.dropCollection(DropCollectionReq.builder().collectionName(COLLECTION).build());
        }

        CreateCollectionReq.CollectionSchema schema = MilvusClientV2.CreateSchema()
                .addField(AddFieldReq.builder().fieldName("id").dataType(DataType.Int64).isPrimaryKey(true).build())
                .addField(AddFieldReq.builder().fieldName("embedding").dataType(DataType.FloatVector).dimension(4).build());

        writer.createCollection(CreateCollectionReq.builder()
                .collectionName(COLLECTION)
                .collectionSchema(schema)
                .indexParams(Collections.singletonList(IndexParam.builder()
                        .fieldName("embedding")
                        .metricType(IndexParam.MetricType.COSINE)
                        .build()))
                .build());

        // write met de reader voor sessie
        insertRow(reader, 0L);
        Thread.sleep(200);
    }

    private static void insertRow(MilvusClientV2 client, long id) {
        JsonObject row = new JsonObject();
        row.addProperty("id", id);
        row.add("embedding", GSON.toJsonTree(SAMPLE_VEC));
        client.insert(InsertReq.builder()
                .collectionName(COLLECTION)
                .data(Collections.singletonList(row))
                .build());
    }

    private static boolean searchById(MilvusClientV2 client, long targetId, ConsistencyLevel level) {
        SearchResp resp = client.search(SearchReq.builder()
                .collectionName(COLLECTION)
                .data(Collections.singletonList(new FloatVec(SAMPLE_VEC)))
                .annsField("embedding")
                .filter("id == " + targetId)
                .limit(1)
                .consistencyLevel(level)
                .build());
        return !resp.getSearchResults().isEmpty() && !resp.getSearchResults().getFirst().isEmpty();
    }

    private static double deltaInMs(long t1, long t2) {
        return (t2 - t1) / 1000000.0;
    }

    private static void writeToCsv(List<String> cvsRows, Platform platform) throws IOException {
        Path dir = Path.of("results");
        Files.createDirectories(dir);
        Path csv = dir.resolve("%s-%s.csv".formatted(platform, LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd_HH-mm-ss"))));
        Files.write(csv, cvsRows);
        System.out.println("csv data: " + csv.toAbsolutePath());
    }

    private static void loadProperties() {
        props = new Properties();
        try (InputStream in = MilvusBenchmarkApplication.class.getResourceAsStream("/config.properties")) {
            if (in == null) {
                throw new IllegalStateException("config.properties not found on classpath (src/main/resources)");
            }
            props.load(in);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

}