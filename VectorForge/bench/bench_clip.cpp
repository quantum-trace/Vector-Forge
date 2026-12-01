#include "vectorforge/collection.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using Vector = std::vector<float>;

constexpr uint32_t kExpectedDim = 512;
constexpr uint32_t kExpectedIndexCount = 529;
constexpr uint32_t kExpectedQueryCount = 132;
constexpr uint32_t kSeed = 20261029;
constexpr uint32_t kEfConstruction = 200;
constexpr size_t kRepetitions = 5;
constexpr size_t kMaxK = 10;

const std::array<size_t, 3> kKValues{1, 5, 10};
const std::array<uint32_t, 3> kMValues{8, 16, 32};
const std::array<uint32_t, 5> kBuildSeeds{42, 123, 456, 789, 2026};
const std::array<size_t, 5> kEfValues{16, 32, 64, 128, 256};

struct Record {
    uint64_t id = 0;
    Vector vector;
};

struct Dataset {
    uint32_t dimension = 0;
    uint32_t index_count = 0;
    uint32_t query_count = 0;
    uint32_t seed = 0;
    std::vector<Record> index;
    std::vector<Record> queries;
};

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;

    std::sort(values.begin(), values.end());

    const size_t i = static_cast<size_t>(
        std::ceil(p * static_cast<double>(values.size())) - 1.0);

    return values[std::min(i, values.size() - 1)];
}

template <typename T>
T read_value(std::ifstream& input) {
    T value{};
    input.read(reinterpret_cast<char*>(&value), sizeof(T));

    if (!input) {
        throw std::runtime_error("Unexpected end of benchmark dataset.");
    }

    return value;
}

Dataset load_dataset(const std::string& path) {
    std::ifstream input(path, std::ios::binary);

    if (!input) {
        throw std::runtime_error("Cannot open dataset: " + path);
    }

    char magic[8]{};
    input.read(magic, sizeof(magic));

    if (!input || std::string(magic, 8) != std::string("VFCB001\0", 8)) {
        throw std::runtime_error("Invalid benchmark dataset magic.");
    }

    Dataset dataset;
    dataset.dimension = read_value<uint32_t>(input);
    dataset.index_count = read_value<uint32_t>(input);
    dataset.query_count = read_value<uint32_t>(input);
    dataset.seed = read_value<uint32_t>(input);

    if (dataset.dimension != kExpectedDim ||
        dataset.index_count != kExpectedIndexCount ||
        dataset.query_count != kExpectedQueryCount ||
        dataset.seed != kSeed) {
        throw std::runtime_error(
            "Dataset header does not match the expected benchmark configuration.");
    }

    const uint64_t record_bytes =
        sizeof(uint64_t) +
        uint64_t(dataset.dimension) * sizeof(float);

    const uint64_t expected_size =
        24ULL +
        uint64_t(dataset.index_count + dataset.query_count) * record_bytes;

    const uint64_t actual_size = std::filesystem::file_size(path);

    if (actual_size != expected_size) {
        throw std::runtime_error("Dataset file size does not match its header.");
    }

    auto read_records = [&](uint32_t count, std::vector<Record>& records) {
        records.reserve(count);

        for (uint32_t i = 0; i < count; ++i) {
            Record record;
            record.id = read_value<uint64_t>(input);
            record.vector.resize(dataset.dimension);

            input.read(
                reinterpret_cast<char*>(record.vector.data()),
                static_cast<std::streamsize>(
                    dataset.dimension * sizeof(float)));

            if (!input) {
                throw std::runtime_error("Truncated vector record.");
            }

            double norm_squared = 0.0;

            for (float value : record.vector) {
                if (!std::isfinite(value)) {
                    throw std::runtime_error("Non-finite vector value detected.");
                }
                norm_squared += double(value) * value;
            }

            const double norm = std::sqrt(norm_squared);

            if (std::abs(norm - 1.0) > 1e-4) {
                throw std::runtime_error("Input vector is not normalized.");
            }

            records.push_back(std::move(record));
        }
    };

    read_records(dataset.index_count, dataset.index);
    read_records(dataset.query_count, dataset.queries);

    if (input.peek() != std::ifstream::traits_type::eof()) {
        throw std::runtime_error("Unexpected trailing data in dataset.");
    }

    std::unordered_set<uint64_t> index_ids;
    for (const auto& record : dataset.index) {
        if (!index_ids.insert(record.id).second) {
            throw std::runtime_error("Duplicate ID in index records.");
        }
    }

    for (const auto& record : dataset.queries) {
        if (index_ids.count(record.id)) {
            throw std::runtime_error("Index/query overlap detected.");
        }
    }

    return dataset;
}

struct GroundTruth {
    std::vector<std::vector<uint64_t>> ids;
    std::array<std::vector<double>, kKValues.size()> exact_latencies;
    uint64_t distance_computations = 0;
};

GroundTruth calculate_ground_truth(
    const vf::Collection& collection,
    const Dataset& dataset) {

    GroundTruth truth;
    truth.ids.reserve(dataset.queries.size());

    // Compute exact top-10 IDs once. These remain the recall reference
    // for every tested k value.
    vf::SearchParams truth_params;
    truth_params.k = kMaxK;
    truth_params.ef = kMaxK;
    truth_params.exact = true;

    for (const auto& query : dataset.queries) {
        vf::SearchStats stats{};
        const auto hits = collection.search(
            query.vector.data(),
            query.vector.size(),
            truth_params,
            &stats);

        if (hits.size() != kMaxK) {
            throw std::runtime_error("Exact search returned fewer than 10 results.");
        }

        std::vector<uint64_t> ids;
        ids.reserve(hits.size());

        for (const auto& hit : hits) {
            ids.push_back(hit.id);
        }

        truth.ids.push_back(std::move(ids));
        truth.distance_computations += stats.dist_computations;
    }

    // Measure exact-search latency separately for each k, using the
    // same warm-up and repetition policy as the HNSW measurements.
    for (size_t ki = 0; ki < kKValues.size(); ++ki) {
        vf::SearchParams params;
        params.k = kKValues[ki];
        params.ef = kKValues[ki];
        params.exact = true;

        auto& latencies = truth.exact_latencies[ki];
        latencies.reserve(dataset.queries.size() * kRepetitions);

        for (const auto& query : dataset.queries) {
            collection.search(
                query.vector.data(),
                query.vector.size(),
                params);
        }

        for (size_t repetition = 0; repetition < kRepetitions; ++repetition) {
            for (const auto& query : dataset.queries) {
                const auto start = Clock::now();
                collection.search(
                    query.vector.data(),
                    query.vector.size(),
                    params);
                latencies.push_back(elapsed_ms(start, Clock::now()));
            }
        }
    }

    return truth;
}

void write_csv_header(std::ofstream& output) {
    output
        << "build_seed,M,ef_construction,ef_search,k,"
        << "recall,p50_ms,p95_ms,p99_ms,"
        << "exact_p50_ms,exact_p95_ms,exact_p99_ms,"
        << "speedup_p50,avg_distance_computations,"
        << "build_ms,vector_bytes,graph_bytes,index_bytes,"
        << "index_count,query_count,repetitions\n";
}

void run_configuration(
    vf::Collection& collection,
    const Dataset& dataset,
    const GroundTruth& truth,
    uint32_t M,
    uint32_t build_seed,
    size_t ef,
    size_t k,
    double build_ms,
    const vf::CollectionStats& memory,
    std::ofstream& output) {

    vf::SearchParams params;
    params.k = k;
    params.ef = ef;

    // Warm-up searches are deliberately excluded from latency measurements.
    for (const auto& query : dataset.queries) {
        collection.search(query.vector.data(), query.vector.size(), params);
    }

    std::vector<double> latencies;
    latencies.reserve(dataset.queries.size() * kRepetitions);

    uint64_t distance_computations = 0;
    size_t correct = 0;
    size_t relevant = 0;

    for (size_t repetition = 0; repetition < kRepetitions; ++repetition) {
        for (size_t qi = 0; qi < dataset.queries.size(); ++qi) {
            const auto& query = dataset.queries[qi];

            vf::SearchStats stats{};

            const auto start = Clock::now();
            const auto hits = collection.search(
                query.vector.data(),
                query.vector.size(),
                params,
                &stats);
            latencies.push_back(elapsed_ms(start, Clock::now()));

            distance_computations += stats.dist_computations;

            // Recall is accumulated only once per query, not once per repetition.
            if (repetition == 0) {
                std::unordered_set<uint64_t> expected(
                    truth.ids[qi].begin(),
                    truth.ids[qi].begin() + static_cast<std::ptrdiff_t>(k));

                for (const auto& hit : hits) {
                    if (expected.count(hit.id)) {
                        ++correct;
                    }
                }

                relevant += std::min(k, truth.ids[qi].size());
            }
        }
    }

    const double recall = relevant
        ? static_cast<double>(correct) / static_cast<double>(relevant)
        : 0.0;

    const double p50 = percentile(latencies, 0.50);
    const double p95 = percentile(latencies, 0.95);
    const double p99 = percentile(latencies, 0.99);

    const auto k_it = std::find(kKValues.begin(), kKValues.end(), k);
    if (k_it == kKValues.end()) {
        throw std::runtime_error("Unsupported k value in benchmark configuration.");
    }
    const size_t ki = static_cast<size_t>(
        std::distance(kKValues.begin(), k_it));
    const auto& exact_latencies = truth.exact_latencies[ki];

    const double exact_p50 = percentile(exact_latencies, 0.50);
    const double exact_p95 = percentile(exact_latencies, 0.95);
    const double exact_p99 = percentile(exact_latencies, 0.99);

    const double speedup = p50 > 0.0 ? exact_p50 / p50 : 0.0;

    const double avg_distance_computations =
        static_cast<double>(distance_computations) /
        static_cast<double>(dataset.queries.size() * kRepetitions);

    output
        << build_seed << ','
        << M << ','
        << kEfConstruction << ','
        << ef << ','
        << k << ','
        << std::setprecision(8) << recall << ','
        << std::fixed << std::setprecision(6)
        << p50 << ','
        << p95 << ','
        << p99 << ','
        << exact_p50 << ','
        << exact_p95 << ','
        << exact_p99 << ','
        << speedup << ','
        << avg_distance_computations << ','
        << build_ms << ','
        << memory.vector_bytes << ','
        << memory.graph_bytes << ','
        << memory.index_bytes << ','
        << dataset.index_count << ','
        << dataset.query_count << ','
        << kRepetitions << '\n';

    output.flush();

    std::cout
        << "seed=" << build_seed
        << " M=" << M
        << " ef=" << ef
        << " k=" << k
        << " recall=" << std::setprecision(5) << recall
        << " p50=" << std::fixed << std::setprecision(4) << p50 << " ms"
        << " p95=" << p95 << " ms"
        << " p99=" << p99 << " ms"
        << " speedup=" << speedup << "x\n";
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        const std::string dataset_path =
            argc > 1 ? argv[1] : "benchmarks/clip_512/clip_benchmark.bin";

        const std::string output_path =
            argc > 2 ? argv[2] : "benchmarks/clip_512/results.csv";

        if (argc > 3) {
            throw std::invalid_argument(
                "Usage: vf_bench_clip [dataset.bin] [results.csv]");
        }

        const Dataset dataset = load_dataset(dataset_path);

        std::cout << "VectorForge real-data CLIP benchmark\n"
                  << "Dataset: " << dataset_path << '\n'
                  << "Dimension: " << dataset.dimension << '\n'
                  << "Metric: cosine\n"
                  << "Indexed vectors: " << dataset.index_count << '\n'
                  << "Held-out queries: " << dataset.query_count << '\n'
                  << "Dataset split seed: " << dataset.seed << '\n'
                  << "efConstruction: " << kEfConstruction << '\n'
                  << "Timed repetitions: " << kRepetitions << "\n\n";

        std::ofstream output(output_path, std::ios::out | std::ios::trunc);

        if (!output) {
            throw std::runtime_error(
                "Cannot create CSV output: " + output_path);
        }

        write_csv_header(output);

        for (const uint32_t M : kMValues) {
            // Exact search is independent of the HNSW build seed.
            // Build a temporary collection to establish ground truth
            // and matched exact latency baselines once for this M.
            vf::CollectionConfig exact_config;
            exact_config.dim = dataset.dimension;
            exact_config.metric = vf::Metric::Cosine;
            exact_config.hnsw.M = M;
            exact_config.hnsw.ef_construction = kEfConstruction;
            exact_config.hnsw.seed = kBuildSeeds.front();
            exact_config.hnsw.heuristic = true;

            vf::Collection exact_collection(exact_config);
            for (const auto& record : dataset.index) {
                exact_collection.upsert(
                    record.id,
                    record.vector.data(),
                    record.vector.size());
            }

            std::cout << "\\nCalculating exact baseline for M=" << M << "...\\n";
            const GroundTruth truth =
                calculate_ground_truth(exact_collection, dataset);

            std::cout << "Exact latency baselines (matched k):\\n";
            for (size_t ki = 0; ki < kKValues.size(); ++ki) {
                const auto& latencies = truth.exact_latencies[ki];
                std::cout
                    << "  k=" << kKValues[ki]
                    << " p50=" << percentile(latencies, 0.50)
                    << " ms, p95=" << percentile(latencies, 0.95)
                    << " ms, p99=" << percentile(latencies, 0.99)
                    << " ms\\n";
            }

            for (const uint32_t build_seed : kBuildSeeds) {
                vf::CollectionConfig config;
                config.dim = dataset.dimension;
                config.metric = vf::Metric::Cosine;
                config.hnsw.M = M;
                config.hnsw.ef_construction = kEfConstruction;
                config.hnsw.seed = build_seed;
                config.hnsw.heuristic = true;

                std::cout
                    << "\\nBuilding collection: M=" << M
                    << " seed=" << build_seed << '\n';

                vf::Collection collection(config);
                const auto build_start = Clock::now();

                for (const auto& record : dataset.index) {
                    collection.upsert(
                        record.id,
                        record.vector.data(),
                        record.vector.size());
                }

                const double build_ms =
                    elapsed_ms(build_start, Clock::now());

                const vf::CollectionStats memory = collection.stats();

                if (memory.live != dataset.index_count) {
                    throw std::runtime_error(
                        "Collection live count does not match dataset.");
                }

                std::cout
                    << "Build time: " << std::fixed << std::setprecision(3)
                    << build_ms << " ms\\n"
                    << "Vector memory: " << memory.vector_bytes << " bytes\\n"
                    << "Graph memory: " << memory.graph_bytes << " bytes\\n"
                    << "Index memory: " << memory.index_bytes << " bytes\\n";

                for (const size_t ef : kEfValues) {
                    for (const size_t k : kKValues) {
                        run_configuration(
                            collection,
                            dataset,
                            truth,
                            M,
                            build_seed,
                            ef,
                            k,
                            build_ms,
                            memory,
                            output);
                    }
                }
            }
        }
        output.close();

        std::cout << "\nBenchmark complete.\n"
                  << "CSV results: " << output_path << '\n'
                  << "Configurations: "
                  << kMValues.size() * kBuildSeeds.size() * kEfValues.size() * kKValues.size()
                  << '\n';

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
