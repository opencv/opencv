// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "perf_precomp.hpp"

#include <algorithm>

namespace opencv_test {

// Parameters are eligible scores, top_k and score order (0=random, 1=ascending, 2=tied).
typedef TestBaseWithParam<tuple<int, int, int> > NMSBoxesTopK;

PERF_TEST_P(NMSBoxesTopK, rect,
    testing::Values(
        make_tuple(128, 32, 0),
        make_tuple(256, 64, 0), make_tuple(256, 1, 0),
        make_tuple(256, 255, 0), make_tuple(256, 0, 0),
        make_tuple(256, 64, 1), make_tuple(256, 64, 2),
        make_tuple(8400, 32, 0), make_tuple(8400, 300, 0),
        make_tuple(8400, 32, 1), make_tuple(8400, 32, 2)))
{
    const int eligible = get<0>(GetParam());
    const int topK = get<1>(GetParam());
    const int scoreOrder = get<2>(GetParam());
    const float scoreThreshold = 0.25f;
    RNG& rng = theRNG();
    std::vector<Rect> boxes;
    std::vector<float> scores;
    // Add a small number of filtered scores to exercise the public filtering step.
    // Exactly 'eligible' scores exceed the threshold.
    for (int i = 0; i < eligible + 16; ++i)
    {
        const int group = rng.uniform(0, 160);
        const int x = (group % 16) * 42 + rng.uniform(0, 35);
        const int y = (group / 16) * 42 + rng.uniform(0, 35);
        const int size = rng.uniform(20, 90);
        boxes.emplace_back(x, y, size, size + rng.uniform(0, 7));
        const int randomScore = rng.uniform(0, 65536);
        float score = 0.5f + static_cast<float>(randomScore) / 131072.0f;
        if (scoreOrder == 1)
            score = 0.5f + 0.5f * static_cast<float>(i) / static_cast<float>(eligible);
        if (scoreOrder == 2)
            score = 0.75f;
        scores.push_back(i < eligible ? score : scoreThreshold);
    }
    ASSERT_EQ(eligible, static_cast<int>(std::count_if(scores.begin(), scores.end(),
              [scoreThreshold](float score) { return score > scoreThreshold; })));

    std::vector<int> indices;
    TEST_CYCLE()
    {
        NMSBoxes(boxes, scores, scoreThreshold, 0.5f, indices, 1.0f, topK);
    }
    SANITY_CHECK_NOTHING();
}

typedef TestBaseWithParam<int> NMSBoxes_Integer;

// Vary the number of distinct objects while keeping the number of input boxes fixed.
PERF_TEST_P(NMSBoxes_Integer, suppression, testing::Values(1, 32, 512))
{
    const int objects = GetParam();
    std::vector<Rect> boxes;
    std::vector<float> scores;
    for (int i = 0; i < 512; ++i)
    {
        const int object = i % objects;
        boxes.emplace_back((object % 32) * 24 + (i / objects) % 3, (object / 32) * 24, 12, 12);
        scores.push_back(1.f - i / 1024.f);
    }
    std::vector<int> indices;
    TEST_CYCLE()
    {
        NMSBoxes(boxes, scores, 0.f, 0.5f, indices);
    }
    ASSERT_EQ(static_cast<size_t>(objects), indices.size());
    SANITY_CHECK_NOTHING();
}

PERF_TEST(NMSBoxes_Integer, mixedSizes)
{
    // An enclosing box ranks sixteenth, followed by near-duplicates of the first box.
    std::vector<Rect> boxes;
    for (int i = 0; i < 15; ++i)
        boxes.emplace_back(16 + i % 5 * 40, 16 + i / 5 * 40, 32, 32);
    boxes.emplace_back(0, 0, 256, 256);
    std::vector<float> scores(15, 0.95f);
    scores.push_back(0.9f);
    for (int i = 0; i < 496; ++i)
    {
        boxes.push_back(boxes.front() + Point(i % 5 - 2, i / 5 % 5 - 2));
        scores.push_back(0.75f - i / 1024.f);
    }

    std::vector<int> indices;
    TEST_CYCLE()
    {
        NMSBoxes(boxes, scores, 0.f, 0.5f, indices);
    }
    ASSERT_EQ(16u, indices.size());
    SANITY_CHECK_NOTHING();
}

// Only the rank of the box suppressing the repeated proposals changes.
PERF_TEST_P(NMSBoxes_Integer, clustered, testing::Values(4, 5))
{
    const int rank = GetParam();
    std::vector<Rect> boxes;
    for (int i = 0; i < 63; ++i)
    {
        if (i == 15)
            boxes.emplace_back(0, 0, 2048, 2048);
        boxes.emplace_back(2 + i % 8 * 14, 2 + i / 8 * 14, 12, 12);
    }
    for (int i = 0; i < 448; ++i)
        boxes.push_back(boxes[rank - 1] + Point(i % 3 - 1, i / 3 % 3 - 1));

    const std::vector<float> scores(boxes.size(), 1.f);
    std::vector<int> indices;
    TEST_CYCLE()
    {
        NMSBoxes(boxes, scores, 0.25f, 0.5f, indices, 1.f, 300);
    }
    ASSERT_EQ(64u, indices.size());
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(NMSBoxes_Integer, filtered, testing::Values(0, 1))
{
    const int eligible = GetParam();
    const std::vector<Rect> boxes(512, Rect(0, 0, 12, 12));
    std::vector<float> scores(boxes.size(), 0.125f);
    std::fill_n(scores.begin(), eligible, 0.75f);

    std::vector<int> indices;
    TEST_CYCLE()
    {
        NMSBoxes(boxes, scores, 0.25f, 0.5f, indices, 1.f, 300);
    }
    ASSERT_EQ(static_cast<size_t>(eligible), indices.size());
    SANITY_CHECK_NOTHING();
}

PERF_TEST_P(NMSBoxes_Integer, disjointSizes, testing::Values(12, 31, 62))
{
    const int side = GetParam();
    // An odd stride varies the position of each box relative to the grid.
    const int step = (side + 4) | 1;
    std::vector<Rect> boxes;
    std::vector<float> scores;
    for (int i = 0; i < 512; ++i)
    {
        boxes.emplace_back((i % 32) * step, (i / 32) * step, side, side);
        scores.push_back(1.f - i / 1024.f);
    }
    std::vector<int> indices;
    TEST_CYCLE()
    {
        NMSBoxes(boxes, scores, 0.f, 0.5f, indices);
    }
    ASSERT_EQ(boxes.size(), indices.size());
    SANITY_CHECK_NOTHING();
}

PERF_TEST(NMSBoxes_Integer, overlappingSuppressors)
{
    // Alternate between two locations, each with two possible suppressors.
    std::vector<Rect> boxes;
    for (int i = 0; i < 16; ++i)
        boxes.emplace_back(15 + 48 * (i % 4), 111 + 48 * (i / 4), 31, 31);
    for (int i = 0; i < 2; ++i)
    {
        boxes[i] = Rect(21 + 192 * i, 15, 31, 31);
        boxes[i + 4] = Rect(9 + 192 * i, 15, 31, 31);
    }
    for (int i = 0; i < 496; ++i)
        boxes.emplace_back(15 + 192 * (i % 2), 15, 31, 31);

    const std::vector<float> scores(boxes.size(), 1.f);
    std::vector<int> indices;
    TEST_CYCLE()
    {
        NMSBoxes(boxes, scores, 0.f, 0.5f, indices);
    }
    ASSERT_EQ(16u, indices.size());
    SANITY_CHECK_NOTHING();
}

} // namespace opencv_test
