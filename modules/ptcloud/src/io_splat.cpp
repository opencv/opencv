// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
// Copyright (C) 2026, BigVision LLC, all rights reserved.
// Third party copyrights are property of their respective owners.

#include "precomp.hpp"

#include "io_splat.hpp"
#include "splat.hpp"
#include <opencv2/core/utils/logger.hpp>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <fstream>
#include <vector>

namespace cv {

bool readSplatFile(const std::string& filename, Mat& splats)
{
    splats.release();

    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file)
    {
        CV_LOG_ERROR(NULL, "Failed to open '" << filename << "'");
        return false;
    }

    const std::streamoff endPos = file.tellg();
    if (endPos < 0)
    {
        CV_LOG_ERROR(NULL, "Failed to determine size of '" << filename << "'");
        return false;
    }

    const uint64_t size = static_cast<uint64_t>(endPos);
    const uint64_t stride = static_cast<uint64_t>(splat::PACKED_STRIDE);
    if (size == 0 || size % stride != 0)
    {
        CV_LOG_ERROR(NULL, "'" << filename << "' is not a .splat file: size " << size
                     << " is not a positive multiple of " << (int)splat::PACKED_STRIDE);
        return false;
    }

    const uint64_t totalCount = size / stride;
    if (totalCount > static_cast<uint64_t>(INT_MAX))
    {
        CV_LOG_ERROR(NULL, "'" << filename << "' has " << totalCount
                     << " splats, exceeding maximum supported row count " << INT_MAX);
        return false;
    }

    file.seekg(0, std::ios::beg);
    if (!file)
    {
        CV_LOG_ERROR(NULL, "Failed to seek '" << filename << "'");
        return false;
    }

    const int n = static_cast<int>(totalCount);
    splats.create(n, GAUSSIAN_SPLAT_STRIDE, CV_32F);

    // Stream in 512 KiB chunks so large scenes do not duplicate the raw file in memory.
    const int chunkRecords = std::min(n, 16384);
    std::vector<uchar> buf(static_cast<size_t>(chunkRecords) * splat::PACKED_STRIDE);

    int offset = 0;
    while (offset < n)
    {
        const int toRead = std::min(chunkRecords, n - offset);
        const std::streamsize bytesToRead =
            static_cast<std::streamsize>(static_cast<size_t>(toRead) * splat::PACKED_STRIDE);
        if (!file.read(reinterpret_cast<char*>(buf.data()), bytesToRead) ||
            file.gcount() != bytesToRead)
        {
            splats.release();
            CV_LOG_ERROR(NULL, "Failed to read '" << filename << "'");
            return false;
        }
        splat::decodePackedRecords(buf.data(), toRead, splats, offset);
        offset += toRead;
    }

    return true;
}

} /* namespace cv */
