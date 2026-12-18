// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

#include "fuzztest/fuzztest.h"
#include "opencv2/core.hpp"
#include "opencv2/imgcodecs.hpp"
#include "opencv2/ts/ts_fuzztest.hpp"

namespace {

static const bool initialized = []() {
    opencv_fuzztest::InitializeOpenCV();
    return true;
}();

constexpr size_t kMaxEncodedBytes = 64 * 1024;

bool IsImageSeedExtension(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    static const char* const kExts[] = {
        ".png", ".jpg", ".jpeg", ".jpe", ".bmp", ".dib",
        ".tif", ".tiff", ".webp", ".gif", ".avif",
        ".jp2", ".j2c", ".jxl", ".exr", ".hdr", ".pic",
        ".pbm", ".pgm", ".ppm", ".pxm", ".pnm", ".pfm", ".pam",
        ".sr", ".ras", ".dcm",
    };
    for (const char* allowed : kExts) {
        if (ext == allowed)
            return true;
    }
    return false;
}

const std::vector<std::string>& LoadRawImageSeeds() {
    static const std::vector<std::string> seeds = []() {
        std::vector<std::string> out;
        const char* data_root = std::getenv("OPENCV_TEST_DATA_PATH");
        if (!data_root || data_root[0] == '\0')
            return out;

        const std::filesystem::path root(data_root);
        static const char* const kSubdirs[] = {
            "highgui/readwrite",
            "highgui/gifsuite",
            "highgui/pngsuite",
        };
        std::vector<std::filesystem::path> files;
        for (const char* sub : kSubdirs) {
            const std::filesystem::path dir = root / sub;
            std::error_code ec;
            if (!std::filesystem::is_directory(dir, ec))
                continue;
            for (const auto& entry : std::filesystem::recursive_directory_iterator(dir, ec)) {
                if (ec)
                    break;
                std::error_code entry_ec;
                if (!entry.is_regular_file(entry_ec) || entry_ec)
                    continue;
                const auto sz = entry.file_size(entry_ec);
                if (entry_ec || sz == 0 || sz > kMaxEncodedBytes)
                    continue;
                if (IsImageSeedExtension(entry.path()))
                    files.push_back(entry.path());
            }
        }
        std::sort(files.begin(), files.end());
        out.reserve(files.size());
        for (const auto& path : files) {
            std::ifstream stream(path, std::ios::binary);
            if (!stream.good())
                continue;
            std::error_code sz_ec;
            const auto sz = std::filesystem::file_size(path, sz_ec);
            if (sz_ec || sz == 0 || sz > kMaxEncodedBytes)
                continue;
            std::string buf(static_cast<size_t>(sz), '\0');
            if (stream.read(&buf[0], static_cast<std::streamsize>(sz)))
                out.push_back(std::move(buf));
        }
        return out;
    }();
    return seeds;
}

std::vector<std::tuple<std::string, int>> LoadImdecodeSeeds() {
    const auto& raw_seeds = LoadRawImageSeeds();
    std::vector<std::tuple<std::string, int>> out;
    out.reserve(raw_seeds.size());
    for (const auto& raw : raw_seeds) {
        out.emplace_back(raw, static_cast<int>(cv::IMREAD_UNCHANGED));
    }
    return out;
}

std::vector<std::tuple<std::string, int, int, int>> LoadImdecodeMultiSeeds() {
    const auto& raw_seeds = LoadRawImageSeeds();
    std::vector<std::tuple<std::string, int, int, int>> out;
    out.reserve(raw_seeds.size());
    for (const auto& raw : raw_seeds) {
        out.emplace_back(raw, static_cast<int>(cv::IMREAD_UNCHANGED), -1, -1);
    }
    return out;
}

std::vector<std::tuple<std::string, int, int>> LoadImdecodeAnimationSeeds() {
    const auto& raw_seeds = LoadRawImageSeeds();
    std::vector<std::tuple<std::string, int, int>> out;
    out.reserve(raw_seeds.size());
    for (const auto& raw : raw_seeds) {
        out.emplace_back(raw, 0, 8);
    }
    return out;
}

auto EncodedImageBytesDomain() {
    return fuzztest::Arbitrary<std::string>().WithMaxSize(kMaxEncodedBytes);
}

auto ImreadFlagsDomain() {
    return fuzztest::OneOf(
        fuzztest::ElementOf<int>({
            cv::IMREAD_UNCHANGED,
            cv::IMREAD_GRAYSCALE,
            cv::IMREAD_COLOR,
            cv::IMREAD_ANYDEPTH,
            cv::IMREAD_ANYCOLOR,
            cv::IMREAD_REDUCED_GRAYSCALE_2,
            cv::IMREAD_REDUCED_COLOR_2,
            cv::IMREAD_IGNORE_ORIENTATION,
        }),
        fuzztest::Arbitrary<int>());
}

cv::Mat MakeByteRow(const std::string& data) {
    if (data.empty())
        return cv::Mat();
    return cv::Mat(1, static_cast<int>(data.size()), CV_8UC1,
                   const_cast<char*>(data.data()));
}

void Fuzz_imdecode(const std::string& data, int flags) {
    try {
        (void)cv::imdecode(MakeByteRow(data), flags);
    } catch (const cv::Exception&) {
        // Expected OpenCV exceptions safely caught
    }
}
FUZZ_TEST(OpencvFuzz_imgcodecs, Fuzz_imdecode)
    .WithDomains(EncodedImageBytesDomain(), ImreadFlagsDomain())
    .WithSeeds(LoadImdecodeSeeds);

void Fuzz_imdecodeWithMetadata(const std::string& data, int flags) {
    try {
        std::vector<int> metadata_types;
        std::vector<cv::Mat> metadata;
        (void)cv::imdecodeWithMetadata(MakeByteRow(data), metadata_types, metadata, flags);
    } catch (const cv::Exception&) {
        // Expected OpenCV exceptions safely caught
    }
}
FUZZ_TEST(OpencvFuzz_imgcodecs, Fuzz_imdecodeWithMetadata)
    .WithDomains(EncodedImageBytesDomain(), ImreadFlagsDomain())
    .WithSeeds(LoadImdecodeSeeds);

void Fuzz_imdecodemulti(const std::string& data, int flags, int start, int end) {
    try {
        std::vector<cv::Mat> mats;
        const cv::Range range = (start < 0 || end < 0) ? cv::Range::all() : cv::Range(start, end);
        (void)cv::imdecodemulti(MakeByteRow(data), flags, mats, range);
    } catch (const cv::Exception&) {
        // Expected OpenCV exceptions safely caught
    }
}
FUZZ_TEST(OpencvFuzz_imgcodecs, Fuzz_imdecodemulti)
    .WithDomains(EncodedImageBytesDomain(),
                 ImreadFlagsDomain(),
                 fuzztest::InRange(-1, 16),
                 fuzztest::InRange(-1, 16))
    .WithSeeds(LoadImdecodeMultiSeeds);

void Fuzz_imdecodeanimation(const std::string& data, int start, int count) {
    try {
        cv::Animation animation;
        (void)cv::imdecodeanimation(MakeByteRow(data), animation, start, count);
    } catch (const cv::Exception&) {
        // Expected OpenCV exceptions safely caught
    }
}
FUZZ_TEST(OpencvFuzz_imgcodecs, Fuzz_imdecodeanimation)
    .WithDomains(EncodedImageBytesDomain(),
                 fuzztest::InRange(0, 16),
                 fuzztest::InRange(0, 16))
    .WithSeeds(LoadImdecodeAnimationSeeds);

} // namespace
