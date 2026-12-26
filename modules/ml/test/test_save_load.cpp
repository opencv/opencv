// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.

#include "test_precomp.hpp"

namespace opencv_test { namespace {


void randomFillCategories(const string & filename, Mat & input)
{
    Mat catMap;
    Mat catCount;
    Mat varIdx;
    std::vector<uchar> varTypes;

    FileStorage fs(filename, FileStorage::READ);
    FileNode root = fs.getFirstTopLevelNode();
    root["cat_map"] >> catMap;
    root["cat_count"] >> catCount;
    root["var_idx"] >> varIdx;
    root["var_type"] >> varTypes;

    int offset = 0;
    int countOffset = 0;
    uint var = 0, varCount = (uint)varTypes.size();
    if (!varIdx.empty())
        varCount = std::min(varCount, (uint)varIdx.total());
    for (; var < varCount; ++var)
    {
        if (varTypes[var] == ml::VAR_CATEGORICAL)
        {
            int size = catCount.at<int>(0, countOffset);
            for (int row = 0; row < input.rows; ++row)
            {
                int randomChosenIndex = offset + ((uint)cv::theRNG()) % size;
                int value = catMap.at<int>(0, randomChosenIndex);
                // Legacy var_type and cat_count use active-variable order;
                // prediction without COMPRESSED_INPUT takes original columns.
                const int inputVar = varIdx.empty() ? (int)var : varIdx.at<int>((int)var);
                input.at<float>(row, inputVar) = (float)value;
            }
            offset += size;
            ++countOffset;
        }
    }
}

//==================================================================================================

typedef tuple<string, string> ML_Legacy_Param;
typedef testing::TestWithParam< ML_Legacy_Param > ML_Legacy_Params;

TEST_P(ML_Legacy_Params, legacy_load)
{
    const string modelName = get<0>(GetParam());
    const string dataName = get<1>(GetParam());
    const string filename = findDataFile("legacy/" + modelName + "_" + dataName + ".xml");
    const bool isTree = modelName == CV_BOOST || modelName == CV_DTREE || modelName == CV_RTREES;

    Ptr<StatModel> model;
    if (modelName == CV_BOOST)
        model = Algorithm::load<Boost>(filename);
    else if (modelName == CV_ANN)
        model = Algorithm::load<ANN_MLP>(filename);
    else if (modelName == CV_DTREE)
        model = Algorithm::load<DTrees>(filename);
    else if (modelName == CV_NBAYES)
        model = Algorithm::load<NormalBayesClassifier>(filename);
    else if (modelName == CV_SVM)
        model = Algorithm::load<SVM>(filename);
    else if (modelName == CV_RTREES)
        model = Algorithm::load<RTrees>(filename);
    else if (modelName == CV_SVMSGD)
        model = Algorithm::load<SVMSGD>(filename);
    ASSERT_TRUE(model);

    Mat input = Mat(isTree ? 10 : 1, model->getVarCount(), CV_32F);
    cv::theRNG().fill(input, RNG::UNIFORM, 0, 40);

    if (isTree)
        randomFillCategories(filename, input);

    Mat output;
    EXPECT_NO_THROW(model->predict(input, output, StatModel::RAW_OUTPUT | (isTree ? DTrees::PREDICT_SUM : 0)));
    // just check if no internal assertions or errors thrown
}

ML_Legacy_Param param_list[] = {
    ML_Legacy_Param(CV_ANN, "waveform"),
    ML_Legacy_Param(CV_BOOST, "adult"),
    ML_Legacy_Param(CV_BOOST, "1"),
    ML_Legacy_Param(CV_BOOST, "2"),
    ML_Legacy_Param(CV_BOOST, "3"),
    ML_Legacy_Param(CV_DTREE, "abalone"),
    ML_Legacy_Param(CV_DTREE, "mushroom"),
    ML_Legacy_Param(CV_NBAYES, "waveform"),
    ML_Legacy_Param(CV_SVM, "poletelecomm"),
    ML_Legacy_Param(CV_SVM, "waveform"),
    ML_Legacy_Param(CV_RTREES, "waveform"),
    ML_Legacy_Param(CV_SVMSGD, "waveform"),
};

INSTANTIATE_TEST_CASE_P(/**/, ML_Legacy_Params, testing::ValuesIn(param_list));

TEST(ML_DTrees, load_bad_categorical_split)
{
    // Train a tree with a categorical input so the model carries a
    // categorical split serialized as an "in"/"not_in" value list.
    const int n = 40;
    Mat samples(n, 1, CV_32F);
    Mat responses(n, 1, CV_32S);
    for (int i = 0; i < n; i++)
    {
        int cat = i % 4;
        samples.at<float>(i, 0) = (float)cat;
        responses.at<int>(i, 0) = (cat == 1 || cat == 2) ? 1 : 0;
    }
    Mat varType(2, 1, CV_8U);
    varType.at<uchar>(0) = ml::VAR_CATEGORICAL;
    varType.at<uchar>(1) = ml::VAR_CATEGORICAL;

    Ptr<ml::TrainData> td = ml::TrainData::create(samples, ml::ROW_SAMPLE, responses,
                                                  noArray(), noArray(), noArray(), varType);
    Ptr<ml::DTrees> dt = ml::DTrees::create();
    dt->setMaxDepth(4);
    dt->setCVFolds(0);
    dt->setMaxCategories(4);
    dt->setMinSampleCount(1);
    dt->train(td);

    const string filename = cv::tempfile(".yml");
    dt->save(filename);

    string model;
    {
        std::ifstream in(filename.c_str());
        std::stringstream ss;
        ss << in.rdbuf();
        model = ss.str();
    }

    // Category values in the split list index a per-split subset bitmask.
    // Injecting a value larger than the number of categories used to write
    // past that bitmask; loading such a model must be rejected, not crash.
    size_t pos = model.find("in:");
    ASSERT_NE(pos, string::npos);
    size_t br = model.find('[', pos);
    ASSERT_NE(br, string::npos);
    model.insert(br + 1, "1000000,");
    {
        std::ofstream out(filename.c_str());
        out << model;
    }

    Ptr<ml::DTrees> bad;
    EXPECT_THROW(bad = ml::DTrees::load(filename), Exception);
    remove(filename.c_str());
}

static std::string modelText(const Ptr<ml::DTrees>& model)
{
    FileStorage fs(".yml", FileStorage::WRITE + FileStorage::MEMORY);
    fs << model->getDefaultName() << "{";
    model->write(fs);
    fs << "}";
    return fs.releaseAndGetString();
}

TEST(ML_DTrees, serialized_guard_table)
{
    const std::string modern = "   format: 3\n   var_all: 3\n   var_count: 2\n";
    const std::string ordered = modern + "   var_type: [ 0, 0, 0 ]\n";
    const std::string categorical = modern + "   var_type: [ 1, 0, 0 ]\n   cat_map: [ 0, 1 ]\n";
    const std::string legacy = "   format: 2\n   var_all: 2\n   var_count: 2\n   var_type: [ 1 ]\n";
    const std::string leaf = "   nodes: [ { value: 1. } ]\n";

    const struct
    {
        const char* name;
        std::string params;
        std::string nodes;
        const char* error;
    } cases[] = {
        {"missing-type", modern, leaf, "'var_type' is missing or empty"},
        {"bad-type", modern + "   var_type: [ 2, 0, 0 ]\n", leaf, "checkRange(varType"},
        {"short-substitution", ordered + "   missing_subst: [ 1. ]\n", leaf,
            "missingSubst.size() == varType.size()"},
        {"response-split", ordered,
            "   nodes: [ { splits: [ { var: 2, le: 5. } ] }, { value: 2. }, { value: 3. } ]\n",
            "(size_t)vi + 1 < varType.size()"},
        {"inactive-split", ordered + "   global_var_idx: 1\n   var_idx: [ 0 ]\n",
            "   nodes: [ { splits: [ { var: 1, le: 5. } ] }, { value: 2. }, { value: 3. } ]\n",
            "compVarIdx[vi] >= 0"},
        {"no-root", ordered, "   nodes: []\n", "root >= 0 && pidx < 0"},
        {"one-child", ordered, "   nodes: [ { splits: [ { var: 0, le: 5. } ] }, { value: 2. } ]\n",
            "root >= 0 && pidx < 0"},
        {"extra-node", ordered, "   nodes: [ { value: 1. }, { value: 2. } ]\n", "i == 0 || pidx >= 0"},
        {"offset-upper", categorical + "   cat_ofs: [ 0, 3, 0, 0 ]\n", leaf, "ofs[1] <= (int)catMap.size()"},
        {"empty-category", categorical + "   cat_ofs: [ 2, 2, 0, 0 ]\n", leaf, "ofs[0] < ofs[1]"},
        {"class-upper", modern + "   is_classifier: 1\n   var_type: [ 0, 0, 1 ]\n   class_labels: [ 0, 1 ]\n",
            "   nodes: [ { value: 2., norm_class_idx: 2 } ]\n", "node.classIdx < (int)classLabels.size()"},
        {"legacy-too-many-indices", legacy + "   var_idx: [ 0, 1 ]\n   cat_count: [ 2 ]\n", leaf,
            "'var_idx' has more entries than 'var_type'"},
        {"legacy-index-out-of-range", legacy + "   var_idx: [ 2 ]\n   cat_count: [ 2 ]\n", leaf,
            "0 <= var && var < varAll"},
        {"legacy-missing-category-count", legacy + "   var_idx: [ 1 ]\n", leaf, "j < counts.size()"},
    };
    for (const auto& test : cases)
    {
        SCOPED_TRACE(test.name);
        const std::string yaml = "%YAML:1.0\n---\nmy_tree:\n" + test.params + test.nodes;
        CV_TEST_EXPECT_EXCEPTION_MESSAGE(Algorithm::loadFromString<ml::DTrees>(yaml), test.error);
    }
}

TEST(ML_DTrees, read_legacy_into_trained_instance)
{
    const Mat samples = (Mat_<float>(4, 1) << 0.f, 1.f, 2.f, 3.f);
    const Mat responses = (Mat_<int>(4, 1) << 0, 0, 1, 1);
    Ptr<ml::DTrees> dt = ml::DTrees::create();
    dt->setMaxDepth(2);
    dt->setCVFolds(0);
    dt->setMinSampleCount(1);
    ASSERT_TRUE(dt->train(samples, ml::ROW_SAMPLE, responses));
    ASSERT_NE(std::string::npos, modelText(dt).find("missing_subst:"));

    const string filename = findDataFile("legacy/dtree_abalone.xml");
    FileStorage fs(filename, FileStorage::READ);
    dt->read(fs.getFirstTopLevelNode());
    Ptr<ml::DTrees> fresh = Algorithm::load<ml::DTrees>(filename);
    ASSERT_FALSE(fresh.empty());
    ASSERT_EQ(fresh->getVarCount(), dt->getVarCount());

    const Mat input(1, fresh->getVarCount(), CV_32F, Scalar(ml::TrainData::missingValue()));
    Mat expected;
    Mat actual;
    fresh->predict(input, expected);
    dt->predict(input, actual);
    EXPECT_EQ(0, cvtest::norm(expected, actual, NORM_INF));
}

TEST(ML_DTrees, subset_prediction_and_load)
{
    Mat samples = (Mat_<float>(4, 4) << 7.f, 10.f, 0.f, 9.f, 7.f, 10.f, 0.f, 9.f,
                                       7.f, 10.f, 1.f, 9.f, 7.f, 10.f, 1.f, 9.f);
    Mat responses = (Mat_<int>(4, 1) << 0, 0, 1, 1);
    Mat varIdx = (Mat_<int>(1, 2) << 0, 2);
    Ptr<ml::TrainData> data = ml::TrainData::create(samples, ml::ROW_SAMPLE, responses, varIdx);
    Ptr<ml::DTrees> model = ml::DTrees::create();
    model->setMaxDepth(1);
    model->setCVFolds(0);
    model->setMinSampleCount(1);
    ASSERT_TRUE(model->train(data));
    ASSERT_FALSE(model->getSplits().empty());
    ASSERT_EQ(2, model->getSplits()[0].varIdx);
    const std::string text = modelText(model);
    const Ptr<ml::DTrees> trees[] = {model, Algorithm::loadFromString<ml::DTrees>(text)};
    Mat compressed(1, 2, CV_32F);
    for (const auto& tree : trees)
    {
        SCOPED_TRACE(tree == model ? "trained" : "loaded");
        ASSERT_FALSE(tree.empty());
        for (int i = 0; i < samples.rows; ++i)
        {
            data->getSample(varIdx, i, compressed.ptr<float>());
            EXPECT_EQ((float)responses.at<int>(i), tree->predict(samples.row(i)));
            EXPECT_EQ((float)responses.at<int>(i),
                tree->predict(compressed, noArray(), ml::StatModel::COMPRESSED_INPUT));
        }
        EXPECT_EQ(0.f, tree->predict(samples.row(0).colRange(0, 3)));
        EXPECT_THROW(tree->predict(samples.row(0).colRange(0, 2)), Exception);
        EXPECT_THROW(tree->predict(compressed.colRange(0, 1), noArray(),
            ml::StatModel::COMPRESSED_INPUT), Exception);
    }
}

TEST(ML_DTrees, boost_subset_training)
{
    Mat samples(40, 5, CV_32F, Scalar(-10));
    Mat responses(40, 1, CV_32S);
    for (int i = 0; i < samples.rows; ++i)
    {
        samples.at<float>(i, 1) = 0.f;
        samples.at<float>(i, 4) = (float)(i % 2);
        responses.at<int>(i) = i % 2;
    }
    Mat varIdx = (Mat_<int>(1, 2) << 1, 4);
    Mat type(6, 1, CV_8U, Scalar(ml::VAR_ORDERED));
    type.at<uchar>(4) = ml::VAR_CATEGORICAL;
    type.at<uchar>(5) = ml::VAR_CATEGORICAL;
    Ptr<ml::TrainData> data = ml::TrainData::create(samples, ml::ROW_SAMPLE,
        responses, varIdx, noArray(), noArray(), type);
    Ptr<ml::Boost> model = ml::Boost::create();
    model->setBoostType(ml::Boost::REAL);
    model->setWeakCount(3);
    model->setMaxDepth(1);
    model->setMinSampleCount(1);
    model->setWeightTrimRate(0.);
    ASSERT_TRUE(model->train(data));
    ASSERT_FALSE(model->getSplits().empty());
    ASSERT_EQ(4, model->getSplits()[0].varIdx);
    Ptr<ml::Boost> loaded = Algorithm::loadFromString<ml::Boost>(modelText(model));
    ASSERT_FALSE(loaded.empty());
    EXPECT_EQ(0.f, loaded->predict(samples.row(0)));
    EXPECT_EQ(1.f, loaded->predict(samples.row(1)));
}

/*TEST(ML_SVM, throw_exception_when_save_untrained_model)
{
    Ptr<cv::ml::SVM> svm;
    string filename = tempfile("svm.xml");
    ASSERT_THROW(svm.save(filename.c_str()), Exception);
    remove(filename.c_str());
}*/

}} // namespace
