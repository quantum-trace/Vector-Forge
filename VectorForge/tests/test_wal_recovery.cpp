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
        ("vf_wal_recovery_" + std::to_string(::getpid()));

    try {
        fs::remove_all(dir);

        vf::CollectionConfig cfg;
        cfg.dim = 3;
        cfg.metric = vf::Metric::Cosine;

        uintmax_t valid_size = 0;

        {
            auto db = vf::Collection::open(dir.string(), cfg);

            const std::vector<float> a{1.0f, 0.0f, 0.0f};
            const std::vector<float> b{0.0f, 1.0f, 0.0f};

            db->upsert(501, a.data(), a.size());
            db->upsert(502, b.data(), b.size());
        }

        const auto wal = dir / "wal.log";
        valid_size = fs::file_size(wal);

        const std::string damaged_tail = "\x08\x00\x00";
        {
            std::ofstream out(wal, std::ios::binary | std::ios::app);
            require(out.good(), "could not open WAL for appending");
            out.write(damaged_tail.data(), damaged_tail.size());
            require(out.good(), "could not append damaged WAL tail");
        }

        const auto damaged_size = fs::file_size(wal);
        require(damaged_size == valid_size + damaged_tail.size(),
                "damaged WAL size is unexpected");

        vf::RecoveryInfo info;
        auto recovered = vf::Collection::open(
            dir.string(), cfg, {}, &info);

        require(recovered->size() == 2,
                "recovery did not preserve both records");
        require(recovered->contains(501), "ID 501 was not recovered");
        require(recovered->contains(502), "ID 502 was not recovered");
        require(info.recovered, "recovery flag was not set");
        require(info.wal_bytes_truncated == damaged_tail.size(),
                "reported truncated byte count is incorrect");
        require(fs::file_size(wal) == valid_size,
                "WAL was not physically truncated");


        std::cout << "Valid WAL bytes: " << valid_size << '\n';
        std::cout << "Damaged WAL bytes: " << damaged_tail.size() << '\n';
        std::cout << "Reported truncated bytes: "
                  << info.wal_bytes_truncated << '\n';
        std::cout << "Recovered records: " << recovered->size() << '\n';
        std::cout << "PASS: torn WAL tail recovery and truncation\n";

        fs::remove_all(dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        fs::remove_all(dir);
        return 1;
    }
}
