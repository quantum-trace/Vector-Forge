#include "vectorforge/collection.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

int main() {
    const auto dir = fs::temp_directory_path() /
        ("vf_checkpoint_recovery_" + std::to_string(::getpid()));

    try {
        fs::remove_all(dir);
        fs::create_directories(dir);

        vf::CollectionConfig cfg;
        cfg.dim = 3;
        cfg.metric = vf::Metric::Cosine;

        const auto wal = dir / "wal.log";
        const auto old_wal = dir / "old_wal.backup";

        {
            auto db = vf::Collection::open(dir.string(), cfg);

            const std::vector<float> a{1.0f, 0.0f, 0.0f};
            const std::vector<float> b{0.0f, 1.0f, 0.0f};

            db->upsert(601, a.data(), a.size());
            db->upsert(602, b.data(), b.size());

            fs::copy_file(wal, old_wal);
            db->checkpoint();

            require(db->size() == 2, "checkpoint changed collection size");
        }

        // Simulate a crash after snapshot publication but before WAL rotation.
        fs::copy_file(old_wal, wal, fs::copy_options::overwrite_existing);

        vf::RecoveryInfo info;
        auto recovered = vf::Collection::open(
            dir.string(), cfg, {}, &info);

        require(recovered->size() == 2,
                "checkpoint recovery lost records");
        require(recovered->contains(601),
                "record 601 missing after recovery");
        require(recovered->contains(602),
                "record 602 missing after recovery");
        require(info.recovered,
                "recovery flag was not set");
        require(info.wal_records_skipped == 2,
                "old WAL records were not correctly skipped");
        require(info.wal_records_replayed == 0,
                "unexpected WAL records were replayed");

        std::cout << "Snapshot LSN: " << info.snapshot_lsn << '\n';
        std::cout << "Old WAL records skipped: "
                  << info.wal_records_skipped << '\n';
        std::cout << "WAL records replayed: "
                  << info.wal_records_replayed << '\n';
        std::cout << "Recovered collection size: "
                  << recovered->size() << '\n';
        std::cout << "PASS: checkpoint crash-window recovery\n";

        recovered.reset();
        fs::remove_all(dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        fs::remove_all(dir);
        return 1;
    }
}
