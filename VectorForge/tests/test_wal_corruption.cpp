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
        ("vf_wal_corruption_" + std::to_string(::getpid()));

    try {
        fs::remove_all(dir);

        vf::CollectionConfig cfg;
        cfg.dim = 3;
        cfg.metric = vf::Metric::Cosine;

        {
            auto db = vf::Collection::open(dir.string(), cfg);

            const std::vector<float> a{1.0f, 0.0f, 0.0f};
            const std::vector<float> b{0.0f, 1.0f, 0.0f};

            db->upsert(501, a.data(), a.size());
            db->upsert(502, b.data(), b.size());
        }

        const auto wal = dir / "wal.log";
        require(fs::file_size(wal) > 65,
                "WAL does not contain enough data for this test");

        // WAL header: 16 bytes.
        // First record: 4-byte length followed by 4-byte CRC.
        // Corrupt the first record's CRC at offset 20.
        {
            std::fstream file(wal, std::ios::binary | std::ios::in | std::ios::out);
            require(file.good(), "could not open WAL");

            file.seekg(20);
            char crc_byte = 0;
            file.read(&crc_byte, 1);
            require(file.good(), "could not read first record CRC");

            crc_byte ^= 0x01;

            file.seekp(20);
            file.write(&crc_byte, 1);
            require(file.good(), "could not corrupt first record CRC");
        }

        bool rejected = false;

        try {
            auto db = vf::Collection::open(dir.string(), cfg);
        } catch (const std::exception& e) {
            const std::string message = e.what();
            std::cout << "Recovery error: " << message << '\n';
            rejected = message.find("checksum mismatch") != std::string::npos;
        }

        require(rejected,
                "middle-of-file WAL checksum corruption was not rejected");

        std::cout << "PASS: middle-of-file WAL corruption rejected\n";

        fs::remove_all(dir);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        fs::remove_all(dir);
        return 1;
    }
}
