// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html.
#include "test_precomp.hpp"

namespace opencv_test { namespace {

class Core_RandTest : public cvtest::BaseTest
{
public:
    Core_RandTest();
protected:
    void run(int);
    bool check_pdf(const Mat& hist, double scale, int dist_type,
                   double& refval, double& realval);
};


Core_RandTest::Core_RandTest()
{
}

static double chi2_p95(int n)
{
    static float chi2_tab95[] = {
        3.841f, 5.991f, 7.815f, 9.488f, 11.07f, 12.59f, 14.07f, 15.51f,
        16.92f, 18.31f, 19.68f, 21.03f, 21.03f, 22.36f, 23.69f, 25.00f,
        26.30f, 27.59f, 28.87f, 30.14f, 31.41f, 32.67f, 33.92f, 35.17f,
        36.42f, 37.65f, 38.89f, 40.11f, 41.34f, 42.56f, 43.77f };
    static const double xp = 1.64;
    CV_Assert(n >= 1);

    if( n <= 30 )
        return chi2_tab95[n-1];
    return n + sqrt((double)2*n)*xp + 0.6666666666666*(xp*xp - 1);
}

bool Core_RandTest::check_pdf(const Mat& hist, double scale,
                            int dist_type, double& refval, double& realval)
{
    Mat hist0(hist.size(), CV_32F);
    const int* H = hist.ptr<int>();
    float* H0 = hist0.ptr<float>();
    int i, hsz = hist.cols;

    double sum = 0;
    for( i = 0; i < hsz; i++ )
        sum += H[i];
    CV_Assert( fabs(1./sum - scale) < FLT_EPSILON );

    if( dist_type == RNG::UNIFORM )
    {
        float scale0 = (float)(1./hsz);
        for( i = 0; i < hsz; i++ )
            H0[i] = scale0;
    }
    else
    {
        double sum2 = 0, r = (hsz-1.)/2;
        double alpha = 2*sqrt(2.)/r, beta = -alpha*r;
        for( i = 0; i < hsz; i++ )
        {
            double x = i*alpha + beta;
            H0[i] = (float)exp(-x*x);
            sum2 += H0[i];
        }
        sum2 = 1./sum2;
        for( i = 0; i < hsz; i++ )
            H0[i] = (float)(H0[i]*sum2);
    }

    double chi2 = 0;
    for( i = 0; i < hsz; i++ )
    {
        double a = H0[i];
        double b = H[i]*scale;
        if( a > DBL_EPSILON )
            chi2 += (a - b)*(a - b)/(a + b);
    }
    realval = chi2;

    double chi2_pval = chi2_p95(hsz - 1 - (dist_type == RNG::NORMAL ? 2 : 0));
    refval = chi2_pval*0.01;
    return realval <= refval;
}

void Core_RandTest::run( int )
{
    static int _ranges[][2] =
    {{ 0, 256 }, { -128, 128 }, { 0, 65536 }, { -32768, 32768 },
        { -1000000, 1000000 }, { -1000, 1000 }, { -1000, 1000 }};

    const int MAX_SDIM = 10;
    const int N = 1000000;
    // slice boundaries are drawn on the historical 2M length and scaled down, so the sequence of
    // case parameters (depth, channels, distribution, ranges) drawn from the same rng is unchanged
    const int N_DRAW = 2000000;
    const int maxSlice = 1000;
    const int MAX_HIST_SIZE = 1000;
    int progress = 0;

    RNG& rng = ts->get_rng();
    RNG tested_rng = theRNG();
    test_case_count = 200;

    for( int idx = 0; idx < test_case_count; idx++ )
    {
        progress = update_progress( progress, idx, test_case_count, 0 );
        ts->update_context( this, idx, false );

        int depth = cvtest::randInt(rng) % (CV_64F+1);
        int c, cn = (cvtest::randInt(rng) % 4) + 1;
        int type = CV_MAKETYPE(depth, cn);
        int dist_type = cvtest::randInt(rng) % (RNG::NORMAL+1);
        int i, k, SZ = N/cn, SZ_DRAW = N_DRAW/cn;
        Scalar A, B;

        double eps = 1.e-4;
        if (depth == CV_64F)
            eps = 1.e-7;

        bool do_sphere_test = dist_type == RNG::UNIFORM;
        Mat arr[2], hist[4];
        int W[] = {0,0,0,0};

        arr[0].create(1, SZ, type);
        arr[1].create(1, SZ, type);
        bool fast_algo = dist_type == RNG::UNIFORM && depth < CV_32F;

        for( c = 0; c < cn; c++ )
        {
            int a, b, hsz;
            if( dist_type == RNG::UNIFORM )
            {
                a = (int)(cvtest::randInt(rng) % (_ranges[depth][1] -
                                              _ranges[depth][0])) + _ranges[depth][0];
                do
                {
                    b = (int)(cvtest::randInt(rng) % (_ranges[depth][1] -
                                                  _ranges[depth][0])) + _ranges[depth][0];
                }
                while( abs(a-b) <= 1 );
                if( a > b )
                    std::swap(a, b);

                unsigned r = (unsigned)(b - a);
                fast_algo = fast_algo && r <= 256 && (r & (r-1)) == 0;
                hsz = min((unsigned)(b - a), (unsigned)MAX_HIST_SIZE);
                do_sphere_test = do_sphere_test && b - a >= 100;
            }
            else
            {
                int vrange = _ranges[depth][1] - _ranges[depth][0];
                int meanrange = vrange/16;
                int mindiv = MAX(vrange/20, 5);
                int maxdiv = MIN(vrange/8, 10000);

                a = cvtest::randInt(rng) % meanrange - meanrange/2 +
                (_ranges[depth][0] + _ranges[depth][1])/2;
                b = cvtest::randInt(rng) % (maxdiv - mindiv) + mindiv;
                hsz = min((unsigned)b*9, (unsigned)MAX_HIST_SIZE);
            }
            A[c] = a;
            B[c] = b;
            hist[c].create(1, hsz, CV_32S);
        }

        cv::RNG saved_rng = tested_rng;
        int maxk = fast_algo ? 0 : 1;
        for( k = 0; k <= maxk; k++ )
        {
            tested_rng = saved_rng;
            int sz = 0, dsz = 0, slice;
            for( slice = 0; slice < maxSlice && sz < SZ_DRAW; slice++, sz += dsz )
            {
                dsz = slice+1 < maxSlice ? (int)(cvtest::randInt(rng) % (SZ_DRAW - sz) + 1) : SZ_DRAW - sz;
                int s0 = (int)((int64)sz*SZ/SZ_DRAW), s1 = (int)((int64)(sz + dsz)*SZ/SZ_DRAW);
                if( s1 > s0 )
                {
                    Mat aslice = arr[k].colRange(s0, s1);
                    tested_rng.fill(aslice, dist_type, A, B);
                }
            }
        }

        if( maxk >= 1 && cvtest::norm(arr[0], arr[1], NORM_INF) > eps)
        {
            ts->printf( cvtest::TS::LOG, "RNG output depends on the array lengths (some generated numbers get lost?)" );
            ts->set_failed_test_info( cvtest::TS::FAIL_INVALID_OUTPUT );
            return;
        }

        for( c = 0; c < cn; c++ )
        {
            const uchar* data = arr[0].ptr();
            int* H = hist[c].ptr<int>();
            int HSZ = hist[c].cols;
            double minVal = dist_type == RNG::UNIFORM ? A[c] : A[c] - B[c]*4;
            double maxVal = dist_type == RNG::UNIFORM ? B[c] : A[c] + B[c]*4;
            double scale = HSZ/(maxVal - minVal);
            double delta = -minVal*scale;

            hist[c] = Scalar::all(0);

            for( i = c; i < SZ*cn; i += cn )
            {
                double val = depth == CV_8U ? ((const uchar*)data)[i] :
                depth == CV_8S ? ((const schar*)data)[i] :
                depth == CV_16U ? ((const ushort*)data)[i] :
                depth == CV_16S ? ((const short*)data)[i] :
                depth == CV_32S ? ((const int*)data)[i] :
                depth == CV_32F ? ((const float*)data)[i] :
                ((const double*)data)[i];
                int ival = cvFloor(val*scale + delta);
                if( (unsigned)ival < (unsigned)HSZ )
                {
                    H[ival]++;
                    W[c]++;
                }
                else if( dist_type == RNG::UNIFORM )
                {
                    if( (minVal <= val && val < maxVal) || (depth >= CV_32F && val == maxVal) )
                    {
                        H[ival < 0 ? 0 : HSZ-1]++;
                        W[c]++;
                    }
                    else
                    {
                        putchar('^');
                    }
                }
            }

            if( dist_type == RNG::UNIFORM && W[c] != SZ )
            {
                ts->printf( cvtest::TS::LOG, "Uniform RNG gave values out of the range [%g,%g) on channel %d/%d\n",
                           A[c], B[c], c, cn);
                ts->set_failed_test_info( cvtest::TS::FAIL_INVALID_OUTPUT );
                return;
            }
            if( dist_type == RNG::NORMAL && W[c] < SZ*.90)
            {
                ts->printf( cvtest::TS::LOG, "Normal RNG gave too many values out of the range (%g+4*%g,%g+4*%g) on channel %d/%d\n",
                           A[c], B[c], A[c], B[c], c, cn);
                ts->set_failed_test_info( cvtest::TS::FAIL_INVALID_OUTPUT );
                return;
            }
            double refval = 0, realval = 0;

            if( !check_pdf(hist[c], 1./W[c], dist_type, refval, realval) )
            {
                ts->printf( cvtest::TS::LOG, "RNG failed Chi-square test "
                           "(got %g vs probable maximum %g) on channel %d/%d\n",
                           realval, refval, c, cn);
                ts->set_failed_test_info( cvtest::TS::FAIL_INVALID_OUTPUT );
                return;
            }
        }

        // Monte-Carlo test. Compute volume of SDIM-dimensional sphere
        // inscribed in [-1,1]^SDIM cube.
        if( do_sphere_test )
        {
            int SDIM = cvtest::randInt(rng) % (MAX_SDIM-1) + 2;
            int N0 = (SZ*cn/SDIM), n = 0;
            double r2 = 0;
            const uchar* data = arr[0].ptr();
            double scale[4], delta[4];
            for( c = 0; c < cn; c++ )
            {
                scale[c] = 2./(B[c] - A[c]);
                delta[c] = -A[c]*scale[c] - 1;
            }

            for( i = k = c = 0; i <= SZ*cn - SDIM; i++, k++, c++ )
            {
                double val = depth == CV_8U ? ((const uchar*)data)[i] :
                depth == CV_8S ? ((const schar*)data)[i] :
                depth == CV_16U ? ((const ushort*)data)[i] :
                depth == CV_16S ? ((const short*)data)[i] :
                depth == CV_32S ? ((const int*)data)[i] :
                depth == CV_32F ? ((const float*)data)[i] : ((const double*)data)[i];
                c &= c < cn ? -1 : 0;
                val = val*scale[c] + delta[c];
                r2 += val*val;
                if( k == SDIM-1 )
                {
                    n += r2 <= 1;
                    r2 = 0;
                    k = -1;
                }
            }

            double V = ((double)n/N0)*(1 << SDIM);

            // the theoretically computed volume
            int sdim = SDIM % 2;
            double V0 = sdim + 1;
            for( sdim += 2; sdim <= SDIM; sdim += 2 )
                V0 *= 2*CV_PI/sdim;

            if( fabs(V - V0) > 0.3*fabs(V0) )
            {
                ts->printf( cvtest::TS::LOG, "RNG failed %d-dim sphere volume test (got %g instead of %g)\n",
                           SDIM, V, V0);
                ts->printf( cvtest::TS::LOG, "depth = %d, N0 = %d\n", depth, N0);
                ts->set_failed_test_info( cvtest::TS::FAIL_INVALID_OUTPUT );
                return;
            }
        }
    }
}

TEST(Core_Rand, quality) { Core_RandTest test; test.safe_run(); }


class Core_RandRangeTest : public cvtest::BaseTest
{
public:
    Core_RandRangeTest() {}
    ~Core_RandRangeTest() {}
protected:
    void run(int)
    {
        Mat a(Size(1280, 720), CV_8U, Scalar(20));
        Mat af(Size(1280, 720), CV_32F, Scalar(20));
        theRNG().fill(a, RNG::UNIFORM, -DBL_MAX, DBL_MAX);
        theRNG().fill(af, RNG::UNIFORM, -DBL_MAX, DBL_MAX);
        int n0 = 0, n255 = 0, nx = 0;
        int nfmin = 0, nfmax = 0, nfx = 0;

        for( int i = 0; i < a.rows; i++ )
            for( int j = 0; j < a.cols; j++ )
            {
                int v = a.at<uchar>(i,j);
                double vf = af.at<float>(i,j);
                if( v == 0 ) n0++;
                else if( v == 255 ) n255++;
                else nx++;
                if( vf < FLT_MAX*-0.999f ) nfmin++;
                else if( vf > FLT_MAX*0.999f ) nfmax++;
                else nfx++;
            }
        CV_Assert( n0 > nx*2 && n255 > nx*2 );
        CV_Assert( nfmin > nfx*2 && nfmax > nfx*2 );
    }
};

TEST(Core_Rand, range) { Core_RandRangeTest test; test.safe_run(); }


TEST(Core_RNG_MT19937, regression)
{
    cv::RNG_MT19937 rng;
    int actual[61] = {0, };
    const size_t length = (sizeof(actual) / sizeof(actual[0]));
    for (int i = 0; i < 10000; ++i )
    {
        actual[(unsigned)(rng.next() ^ i) % length]++;
    }

    int expected[length] = {
        177, 158, 180, 177,  160, 179, 143, 162,
        177, 144, 170, 174,  165, 168, 168, 156,
        177, 157, 159, 169,  177, 182, 166, 154,
        144, 180, 168, 152,  170, 187, 160, 145,
        139, 164, 157, 179,  148, 183, 159, 160,
        196, 184, 149, 142,  162, 148, 163, 152,
        168, 173, 160, 181,  172, 181, 155, 153,
        158, 171, 138, 150,  150 };

    for (size_t i = 0; i < length; ++i)
    {
        ASSERT_EQ(expected[i], actual[i]);
    }
}


TEST(Core_Rand, Regression_Stack_Corruption)
{
    int bufsz = 128; //enough for 14 doubles
    AutoBuffer<uchar> buffer(bufsz);
    size_t offset = 0;
    cv::Mat_<cv::Point2d> x(2, 3, (cv::Point2d*)(buffer.data()+offset));
    offset += x.total()*x.elemSize();
    double& param1 = *(double*)(buffer.data()+offset);
    offset += sizeof(double);
    double& param2 = *(double*)(buffer.data()+offset);
    param1 = -9; param2 = 2;

    cv::theRNG().fill(x, cv::RNG::NORMAL, param1, param2);

    ASSERT_EQ(param1, -9);
    ASSERT_EQ(param2,  2);
}


class RandRowFillParallelLoopBody : public cv::ParallelLoopBody
{
public:
    RandRowFillParallelLoopBody(Mat& dst) : dst_(dst) {}
    ~RandRowFillParallelLoopBody() {}
    void operator()(const cv::Range& r) const
    {
        cv::RNG rng = cv::theRNG(); // copy state
        for (int y = r.start; y < r.end; y++)
        {
            cv::theRNG() = cv::RNG(rng.state + y); // seed is based on processed row
            cv::randu(dst_.row(y), Scalar(-100), Scalar(100));
        }
        // theRNG() state is changed here (but state collision has low probability, so we don't check this)
    }
protected:
    Mat& dst_;
};

TEST(Core_Rand, parallel_for_stable_results)
{
    cv::RNG rng = cv::theRNG(); // save rng state
    Mat dst1(1000, 100, CV_8SC1);
    parallel_for_(cv::Range(0, dst1.rows), RandRowFillParallelLoopBody(dst1));

    cv::theRNG() = rng; // restore rng state
    Mat dst2(1000, 100, CV_8SC1);
    parallel_for_(cv::Range(0, dst2.rows), RandRowFillParallelLoopBody(dst2));

    ASSERT_EQ(0, countNonZero(dst1 != dst2));
}

typedef tuple<int, Size, double> RandShuffleParam;
typedef testing::TestWithParam<RandShuffleParam> Core_RandShuffleFactor;

static Mat makeSequence(int depth, Size sz)
{
    Mat m(sz, depth);
    Mat seq(1, (int)m.total(), CV_32S);
    for (int i = 0; i < seq.cols; i++) seq.at<int>(i) = i;
    seq.convertTo(m.reshape(1, 1), depth);
    return m;
}

// Reference written from the documented behavior: round(total*f) swaps, in swap k element
// k % n is exchanged with element rng % n. Returns the row-major element order as an index
// permutation of 0..n-1.
static std::vector<int> refShuffleOrder(size_t n, double f, RNG& rng)
{
    std::vector<int> order(n);
    for (size_t i = 0; i < n; i++) order[i] = (int)i;
    const double swaps = f > 0 ? std::floor(f * (double)n + 0.5) : 0;
    for (double k = 0; k < swaps; k++)
        std::swap(order[(size_t)k % n], order[(unsigned)rng % (unsigned)n]);
    return order;
}

static void expectOrder(const Mat& m, const std::vector<int>& order)
{
    ASSERT_EQ(order.size(), m.total());
    Mat flat = m.clone().reshape(1, 1);
    Mat vals;
    flat.convertTo(vals, CV_32S);
    for (size_t k = 0; k < order.size(); k++)
        ASSERT_EQ(order[k], vals.at<int>((int)k)) << "element " << k;
}

TEST_P(Core_RandShuffleFactor, matches_reference)
{
    const int depth = get<0>(GetParam());
    const Size sz = get<1>(GetParam());
    const double f = get<2>(GetParam());

    const uint64 seed = theRNG().next() + 1;
    RNG ref_rng(seed), rng(seed);
    Mat m = makeSequence(depth, sz);
    randShuffle(m, f, &rng);
    expectOrder(m, refShuffleOrder(m.total(), f, ref_rng));
}

INSTANTIATE_TEST_CASE_P(/**/, Core_RandShuffleFactor, testing::Combine(
    testing::Values(CV_8U, CV_16S, CV_32F, CV_64F),
    testing::Values(Size(1, 1), Size(1, 7), Size(17, 5)),
    testing::Values(-3., 0., 0.5, 1., 2.5, 4.)));

TEST(Core_RandShuffle, non_continuous_roi_matches_reference)
{
    Mat big = makeSequence(CV_32S, Size(20, 9));
    Mat roi = big(Rect(3, 2, 11, 5));
    ASSERT_FALSE(roi.isContinuous());
    for (int y = 0; y < roi.rows; y++)
        for (int x = 0; x < roi.cols; x++)
            roi.at<int>(y, x) = y * roi.cols + x;

    const uint64 seed = theRNG().next() + 1;
    RNG ref_rng(seed), rng(seed);
    randShuffle(roi, 2.5, &rng);
    expectOrder(roi, refShuffleOrder(roi.total(), 2.5, ref_rng));
}

TEST(Core_RandShuffle, rejects_non_finite_factor)
{
    Mat m = makeSequence(CV_8U, Size(4, 1));
    EXPECT_THROW(randShuffle(m, std::numeric_limits<double>::quiet_NaN()), cv::Exception);
    EXPECT_THROW(randShuffle(m, std::numeric_limits<double>::infinity()), cv::Exception);
}

// ---- RNGFast ------------------------------------------------------------------------------

// Independent scalar model of the documented stream: 16 SFC32 lanes sharing one counter.
class RNGFastRef
{
public:
    explicit RNGFastRef(uint64 seed)
    {
        uint64 sm = seed;
        for (int i = 0; i < 48; i += 2)
        {
            sm += 0x9E3779B97F4A7C15ULL;
            uint64 z = sm;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
            z ^= z >> 31;
            s_[i / 16][i % 16] = (unsigned)z;
            s_[(i + 1) / 16][(i + 1) % 16] = (unsigned)(z >> 32);
        }
        cnt_ = 1;
        for (int i = 0; i < 16; i++)
            step();
    }
    std::vector<unsigned> words(size_t n)
    {
        std::vector<unsigned> out;
        while (out.size() < n)
            step(&out);
        out.resize(n);
        return out;
    }
private:
    void step(std::vector<unsigned>* out = 0)
    {
        for (int l = 0; l < 16; l++)
        {
            unsigned& a = s_[0][l]; unsigned& b = s_[1][l]; unsigned& c = s_[2][l];
            const unsigned t = a + b + cnt_;
            a = b ^ (b >> 9);
            b = c + (c << 3);
            c = ((c << 21) | (c >> 11)) + t;
            if (out)
                out->push_back(t);
        }
        cnt_++;
    }
    unsigned s_[3][16];
    unsigned cnt_;
};

static double moment(const Mat& m, int k, double mean = 0)
{
    double s = 0;
    for (int i = 0; i < (int)m.total(); i++)
        s += std::pow((double)m.at<float>(i) - mean, k);
    return s / m.total();
}

TEST(Core_RNGFast, stream_matches_scalar_model)
{
    for (uint64 seed : { (uint64)0, (uint64)1, (uint64)0xFFFFFFFFULL, (uint64)0x123456789ABCDEF0ULL })
    {
        RNGFast rng(seed);
        const std::vector<unsigned> ref = RNGFastRef(seed).words(300);
        for (size_t i = 0; i < ref.size(); i++)
            ASSERT_EQ(ref[i], rng.next()) << "seed " << seed << " word " << i;
    }
}

TEST(Core_RNGFast, default_seed_equals_explicit)
{
    RNGFast a, b(0xFFFFFFFFULL);
    for (int i = 0; i < 50; i++)
        ASSERT_EQ(a.next(), b.next());
}

TEST(Core_RNGFast, fills_match_scalar_model)
{
    const uint64 seed = 7;
    const int n = 1000;   // not a multiple of 16: exercises the tail
    const std::vector<unsigned> ref = RNGFastRef(seed).words(n);
    {   // CV_8U with range 256 returns the stream bytes
        Mat m(1, n, CV_8UC1);
        RNGFast(seed).fill(m, RNG::UNIFORM, 0, 256);
        for (int i = 0; i < n; i++)
            ASSERT_EQ((uchar)(ref[i / 4] >> (8 * (i % 4))), m.at<uchar>(i)) << i;
    }
    {   // CV_8S with range 256 reinterprets the same bytes
        Mat m(1, n, CV_8SC1);
        RNGFast(seed).fill(m, RNG::UNIFORM, -128, 128);
        for (int i = 0; i < n; i++)
            ASSERT_EQ((schar)(ref[i / 4] >> (8 * (i % 4))), m.at<schar>(i)) << i;
    }
    {   // other 8-bit ranges: 16-bit multiply-high of the stream halves
        Mat m(1, n, CV_8UC1);
        RNGFast(seed).fill(m, RNG::UNIFORM, 10, 60);
        for (int i = 0; i < n; i++)
        {
            const unsigned x = (ref[i / 2] >> (16 * (i % 2))) & 0xFFFF;
            ASSERT_EQ(10 + (int)((x * 50u) >> 16), (int)m.at<uchar>(i)) << i;
        }
    }
    {   // 32-bit signed range: 32-bit multiply-high
        Mat m(1, n, CV_32SC1);
        RNGFast(seed).fill(m, RNG::UNIFORM, -1000, 5000);
        for (int i = 0; i < n; i++)
            ASSERT_EQ(-1000 + (int)(((uint64)ref[i] * 6000) >> 32), m.at<int>(i)) << i;
    }
    {   // float uniform: 24 bits scaled by a multiply and then an add, each rounded to float
        Mat m(1, n, CV_32FC1);
        RNGFast(seed).fill(m, RNG::UNIFORM, -2, 3);
        const float scale = 5.f * (1.f / 16777216.f);
        for (int i = 0; i < n; i++)
        {
            volatile float prod = (float)(int)(ref[i] >> 8) * scale;   // volatile: no fused multiply-add
            const float x = prod + -2.f;
            ASSERT_EQ(x, m.at<float>(i)) << i;
        }
    }
}

// The golden hash pins the float output on every CPU target. To compare the dispatch targets run the
// test with OPENCV_CPU_DISABLE set to the features to turn off (for example AVX512-SKX,AVX2).
TEST(Core_RNGFast, output_is_identical_on_all_cpu_targets)
{
    Mat nf(1, 4099, CV_32FC1), uf(1, 4099, CV_32FC1);
    RNGFast rng(2024);
    rng.fill(nf, RNG::NORMAL, 1.5, 2.5);
    rng.fill(uf, RNG::UNIFORM, -3, 7);
    uint64 h = 1469598103934665603ULL;
    for (int i = 0; i < (int)nf.total(); i++)
    {
        unsigned u;
        std::memcpy(&u, nf.ptr<float>() + i, 4);
        h = (h ^ u) * 1099511628211ULL;
        std::memcpy(&u, uf.ptr<float>() + i, 4);
        h = (h ^ u) * 1099511628211ULL;
    }
    EXPECT_EQ((uint64)12743413120832986584ULL, h);
}

typedef testing::TestWithParam<int> Core_RNGFast_Depth;

TEST_P(Core_RNGFast_Depth, uniform_range_and_mean)
{
    const int depth = GetParam();
    struct Range { double a, b; };
    static const Range f32[] = { {0, 1}, {-1, 1}, {1e-3, 2e-3}, {1000, 1001}, {-1e9, 1e9}, {0, 255} };
    static const Range u8[] = { {0, 256}, {0, 255}, {0, 2}, {5, 6}, {100, 228}, {17, 200}, {250, 256} };
    static const Range s8[] = { {-128, 128}, {-128, 127}, {-5, 5}, {0, 1}, {-100, 100} };
    static const Range u16[] = { {0, 65536}, {10, 20}, {60000, 65536} };
    static const Range s16[] = { {-32768, 32768}, {-7, 9}, {1000, 30000} };
    static const Range s32[] = { {-2147483648.0, 2147483648.0}, {0, 3}, {-1000000, 1000001} };
    const Range* ranges = s32;
    size_t numRanges = sizeof(s32) / sizeof(s32[0]);
    switch (depth)
    {
    case CV_32F: ranges = f32; numRanges = sizeof(f32) / sizeof(f32[0]); break;
    case CV_8U: ranges = u8; numRanges = sizeof(u8) / sizeof(u8[0]); break;
    case CV_8S: ranges = s8; numRanges = sizeof(s8) / sizeof(s8[0]); break;
    case CV_16U: ranges = u16; numRanges = sizeof(u16) / sizeof(u16[0]); break;
    case CV_16S: ranges = s16; numRanges = sizeof(s16) / sizeof(s16[0]); break;
    default: break;
    }

    for (size_t ri = 0; ri < numRanges; ri++)
    {
        const Range& r = ranges[ri];
        Mat m(317, 211, CV_MAKETYPE(depth, 3));
        RNGFast rng(depth * 100 + (uint64)r.b);
        rng.fill(m, RNG::UNIFORM, r.a, r.b);
        Mat f;
        m.reshape(1).convertTo(f, CV_64F);
        double mn, mx;
        minMaxLoc(f, &mn, &mx);
        EXPECT_GE(mn, r.a) << "depth " << depth << " range [" << r.a << ", " << r.b << ")";
        EXPECT_LT(mx, r.b) << "depth " << depth << " range [" << r.a << ", " << r.b << ")";
        Scalar mean, sd;
        meanStdDev(f, mean, sd);
        const double expMean = 0.5 * (r.a + r.b - (depth == CV_32F ? 0 : 1)), width = r.b - r.a;
        const double expSd = depth == CV_32F ? width / std::sqrt(12.) : std::sqrt((width * width - 1) / 12.);
        const double n = (double)f.total();
        EXPECT_NEAR(expMean, mean[0], 6 * expSd / std::sqrt(n) + 1e-9 * width)
            << "depth " << depth << " range [" << r.a << ", " << r.b << ")";
        EXPECT_NEAR(expSd, sd[0], 0.01 * expSd + 1e-6) << "depth " << depth << " range [" << r.a << ", " << r.b << ")";
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_RNGFast_Depth,
    testing::Values((int)CV_8U, (int)CV_8S, (int)CV_16U, (int)CV_16S, (int)CV_32S, (int)CV_32F));

TEST(Core_RNGFast, float_uniform_never_reaches_upper_bound)
{
    // Ranges whose scaled value rounds to the bound in float without the clamp.
    const double ranges[][2] = { {0, 1}, {1, 1.0000002}, {16777216, 16777220}, {-1, 0}, {-1e-30, 1e-30}, {3, 3.000001} };
    for (const auto& r : ranges)
    {
        Mat m(1, 1 << 20, CV_32FC1);
        RNGFast rng(5);
        rng.fill(m, RNG::UNIFORM, r[0], r[1]);
        double mn, mx;
        minMaxLoc(m, &mn, &mx);
        EXPECT_GE(mn, r[0]);
        EXPECT_LT(mx, r[1]);
    }
}

TEST(Core_RNGFast, float_uniform_bounds_not_representable_in_float)
{
    // The bounds fall between floats; every output must still lie in [a, b) as doubles. The first range
    // holds the single float 1 + 2^-23 and the last one the single float 16777218.
    const double ranges[][2] = { {1.00000001, 1.0000002}, {-1.0000002, -1.00000001}, {0.1, 0.1000001},
                                 {1e-9, 3e-9}, {16777217., 16777219.} };
    for (const auto& r : ranges)
    {
        Mat m(1, 4099, CV_32FC1);
        RNGFast(6).fill(m, RNG::UNIFORM, r[0], r[1]);
        double mn, mx;
        minMaxLoc(m, &mn, &mx);
        EXPECT_GE(mn, r[0]) << "[" << r[0] << ", " << r[1] << ")";
        EXPECT_LT(mx, r[1]) << "[" << r[0] << ", " << r[1] << ")";
    }
}

TEST(Core_RNGFast, int32_uniform_at_the_depth_limits)
{
    const double imax = 2147483647.0, imin = -2147483648.0;
    Mat m(1, 100, CV_32SC1);
    RNGFast(1).fill(m, RNG::UNIFORM, imax, imax + 1);
    EXPECT_EQ(0, cvtest::norm(m, Mat(m.size(), CV_32SC1, Scalar(INT_MAX)), NORM_INF));
    RNGFast(1).fill(m, RNG::UNIFORM, imin, imin + 1);
    EXPECT_EQ(0, cvtest::norm(m, Mat(m.size(), CV_32SC1, Scalar(INT_MIN)), NORM_INF));
    RNGFast(1).fill(m, RNG::UNIFORM, imax - 1, 1e12);   // the upper bound saturates to INT_MAX + 1
    double mn, mx;
    minMaxLoc(m, &mn, &mx);
    EXPECT_GE(mn, imax - 1);
    EXPECT_LE(mx, imax);
}

typedef testing::TestWithParam<tuple<int, double, double> > Core_RNGFast_Roi;

TEST_P(Core_RNGFast_Roi, packed_depths_match_a_contiguous_clone)
{
    const int depth = get<0>(GetParam());
    const double a = get<1>(GetParam()), b = get<2>(GetParam());
    for (int channels = 1; channels <= 3; channels += 2)
    {
        const int type = CV_MAKETYPE(depth, channels);
        Mat big(20, 30, type, Scalar::all(1));
        Mat roi = big(Rect(2, 3, 7, 5));
        RNGFast roiRng(4), cloneRng(4);
        roiRng.fill(roi, RNG::UNIFORM, a, b);
        Mat clone(5, 7, type);
        cloneRng.fill(clone, RNG::UNIFORM, a, b);
        EXPECT_EQ(0, cvtest::norm(clone, roi, NORM_INF)) << "depth " << depth << " channels " << channels;
        EXPECT_EQ(cloneRng.next(), roiRng.next()) << "generator state after the fill";
    }
}

INSTANTIATE_TEST_CASE_P(/**/, Core_RNGFast_Roi, testing::Values(
    make_tuple((int)CV_8U, 0., 256.), make_tuple((int)CV_8U, 10., 60.),
    make_tuple((int)CV_8S, -128., 128.), make_tuple((int)CV_8S, -5., 5.),
    make_tuple((int)CV_16S, -7., 9.), make_tuple((int)CV_32S, 0., 3.)));

TEST(Core_RNGFast, normal_extreme_stddev)
{
    for (double sigma : { 1e20, 1e-26, 3e38 })
    {
        Mat m(1, 4099, CV_32FC1);
        RNGFast(2).fill(m, RNG::NORMAL, 0, sigma);
        int finite = 0, nonzero = 0;
        double sumSq = 0;
        for (int i = 0; i < (int)m.total(); i++)
        {
            const double v = m.at<float>(i);
            finite += std::isfinite(v);
            nonzero += v != 0;
            sumSq += v * v / (sigma * sigma);
        }
        // The largest |z| is about 5.77, so only sigma near FLT_MAX can leave the float range.
        if (sigma < 1e38)
        {
            EXPECT_EQ((int)m.total(), finite) << "sigma " << sigma;
        }
        EXPECT_EQ((int)m.total(), nonzero) << "sigma " << sigma;
        if (finite == (int)m.total())
        {
            EXPECT_NEAR(1., sumSq / m.total(), 0.15) << "sigma " << sigma;
        }
    }
}

TEST(Core_RNGFast, normal_extreme_stddev_matches_unit_draws)
{
    // The unit normal z = radius * sin/cos is at most about 5.8, so z * sigma fits in float for much
    // larger sigma than radius * sigma does. Every such output must be finite and equal z * sigma.
    Mat unit(1, 4099, CV_32FC1);
    RNGFast(2).fill(unit, RNG::NORMAL, 0, 1);
    for (double sigma : { 2e38, 3e38, (double)FLT_MAX, 1e-30, 1e-38 })
    {
        Mat m(1, 4099, CV_32FC1);
        RNGFast(2).fill(m, RNG::NORMAL, 0, sigma);
        const float fs = (float)sigma;
        for (int i = 0; i < (int)m.total(); i++)
        {
            const double want = (double)unit.at<float>(i) * fs;
            if (std::fabs(want) > FLT_MAX)
                continue;
            ASSERT_TRUE(std::isfinite(m.at<float>(i))) << "sigma " << sigma << " index " << i;
            ASSERT_EQ((float)want, m.at<float>(i)) << "sigma " << sigma << " index " << i;
        }
    }
}

typedef testing::TestWithParam<tuple<double, double> > Core_RNGFast_NormalMean;

TEST_P(Core_RNGFast_NormalMean, outputs_that_fit_in_float_are_finite)
{
    // sigma * z can exceed FLT_MAX while sigma * z + mean still fits in float; the sum must not be
    // spoiled by an overflowing intermediate.
    const double mean = get<0>(GetParam()), sigma = get<1>(GetParam());
    Mat unit(1, 4099, CV_32FC1), m(1, 4099, CV_32FC1);
    RNGFast(2).fill(unit, RNG::NORMAL, 0, 1);
    RNGFast(2).fill(m, RNG::NORMAL, mean, sigma);
    int checked = 0;
    for (int i = 0; i < (int)m.total(); i++)
    {
        const double want = (double)unit.at<float>(i) * (double)(float)sigma + (double)(float)mean;
        if (std::fabs(want) > FLT_MAX * 0.999)
            continue;
        ASSERT_TRUE(std::isfinite(m.at<float>(i))) << "index " << i;
        ASSERT_NEAR(want, m.at<float>(i), 1e-6 * std::max(std::fabs(want), std::fabs(mean))) << "index " << i;
        if (std::fabs((double)unit.at<float>(i) * (double)(float)sigma) > FLT_MAX)
            checked++;
    }
    EXPECT_GT(checked, 0) << "no draw reached the case where sigma * z alone overflows";
}

INSTANTIATE_TEST_CASE_P(/**/, Core_RNGFast_NormalMean, testing::Values(
    make_tuple(2e38, 2e38), make_tuple(-2e38, 2e38), make_tuple(2e38, 3e38), make_tuple(-3e38, 3e38)));

TEST(Core_RNGFast, uniform_float_is_flat)
{
    Mat m(1, 4 << 20, CV_32FC1);
    RNGFast(3).fill(m, RNG::UNIFORM, 0, 1);
    const int bins = 64;
    std::vector<double> hist(bins, 0.);
    for (int i = 0; i < (int)m.total(); i++)
        hist[std::min(bins - 1, (int)(m.at<float>(i) * bins))]++;
    double chi2 = 0;
    const double e = (double)m.total() / bins;
    for (double h : hist)
        chi2 += (h - e) * (h - e) / e;
    EXPECT_LT(chi2, 63 + 6 * std::sqrt(2. * 63)) << "chi-square of 64 equal bins";
}

TEST(Core_RNGFast, normal_moments_and_tails)
{
    const double mean = -3, sigma = 2.5;
    Mat m(2048, 2048, CV_32FC1);
    RNGFast(11).fill(m, RNG::NORMAL, mean, sigma);
    const double n = (double)m.total();
    const double mu = moment(m, 1), var = moment(m, 2, mu), sd = std::sqrt(var);
    const double skew = moment(m, 3, mu) / (var * sd), kurt = moment(m, 4, mu) / (var * var);
    EXPECT_NEAR(mean, mu, 6 * sigma / std::sqrt(n));
    EXPECT_NEAR(sigma, sd, 6 * sigma / std::sqrt(2 * n));
    EXPECT_NEAR(0., skew, 6 * std::sqrt(6. / n));
    EXPECT_NEAR(3., kurt, 6 * std::sqrt(24. / n));
    // Compare the histogram with the normal CDF.
    const int bins = 40;
    std::vector<double> hist(bins, 0.);
    const double lo = -4, hi = 4;
    for (int i = 0; i < (int)m.total(); i++)
    {
        const double z = (m.at<float>(i) - mean) / sigma;
        if (z >= lo && z < hi)
            hist[(int)((z - lo) / (hi - lo) * bins)]++;
    }
    double chi2 = 0;
    for (int b = 0; b < bins; b++)
    {
        const double p = 0.5 * (std::erf((lo + (b + 1) * (hi - lo) / bins) / std::sqrt(2.)) -
                                std::erf((lo + b * (hi - lo) / bins) / std::sqrt(2.)));
        const double e = n * p;
        chi2 += (hist[b] - e) * (hist[b] - e) / e;
    }
    EXPECT_LT(chi2, 39 + 6 * std::sqrt(2. * 39));
}

TEST(Core_RNGFast, normal_zero_sigma_gives_mean)
{
    Mat m(33, 77, CV_32FC1);
    RNGFast(1).fill(m, RNG::NORMAL, 4.25, 0);
    EXPECT_EQ(0, cvtest::norm(m, Mat(m.size(), CV_32FC1, Scalar(4.25)), NORM_INF));
}

TEST(Core_RNGFast, seed_reset_reproduces_and_consecutive_fills_differ)
{
    RNGFast rng(42);
    Mat a(100, 100, CV_32FC3), b(100, 100, CV_32FC3), c(100, 100, CV_32FC3);
    rng.fill(a, RNG::NORMAL, 0, 1);
    rng.fill(b, RNG::NORMAL, 0, 1);
    EXPECT_GT(cvtest::norm(a, b, NORM_INF), 0.1);
    rng.seed(42);
    rng.fill(c, RNG::NORMAL, 0, 1);
    EXPECT_EQ(0, cvtest::norm(a, c, NORM_INF));
}

typedef testing::TestWithParam<tuple<int, int>> Core_RNGFast_Split;

TEST_P(Core_RNGFast_Split, split_calls_equal_one_call)
{
    const int depth = get<0>(GetParam());
    const int dist = get<1>(GetParam());
    if (dist == RNG::NORMAL && depth != CV_32F)
        return;
    const double a = dist == RNG::NORMAL ? 1 : 0, b = dist == RNG::NORMAL ? 3 : (depth == CV_32F ? 5 : 100);
    const int total = 4096 + 28;
    // Split points are multiples of the word granularity (4 elements covers every depth).
    const int cuts[] = { 0, 4, 20, 36, 1000, 2048, 2052, 4000, total };
    Mat whole(1, total, depth);
    RNGFast(9).fill(whole, dist, a, b);
    Mat parts(1, total, depth);
    RNGFast rng(9);
    for (size_t i = 0; i + 1 < sizeof(cuts) / sizeof(cuts[0]); i++)
    {
        Mat piece = parts.colRange(cuts[i], cuts[i + 1]);
        if (!piece.empty())
            rng.fill(piece, dist, a, b);
    }
    EXPECT_EQ(0, cvtest::norm(whole, parts, NORM_INF));
}

INSTANTIATE_TEST_CASE_P(/**/, Core_RNGFast_Split,
    testing::Combine(testing::Values((int)CV_8U, (int)CV_8S, (int)CV_16U, (int)CV_16S, (int)CV_32S, (int)CV_32F),
                     testing::Values((int)RNG::UNIFORM, (int)RNG::NORMAL)));

TEST(Core_RNGFast, roi_and_strides_do_not_change_the_values)
{
    Mat big(40, 50, CV_32FC3, Scalar::all(-1));
    Mat roi = big(Rect(3, 4, 17, 13));
    RNGFast(77).fill(roi, RNG::UNIFORM, 0, 1);
    Mat expect(13, 17, CV_32FC3);
    RNGFast(77).fill(expect, RNG::UNIFORM, 0, 1);
    EXPECT_EQ(0, cvtest::norm(expect, roi, NORM_INF));
    Mat outside = big.clone();
    outside(Rect(3, 4, 17, 13)).setTo(Scalar::all(-1));
    EXPECT_EQ(0, cvtest::norm(outside, Mat(big.size(), big.type(), Scalar::all(-1)), NORM_INF)) << "pixels outside the ROI changed";
}

TEST(Core_RNGFast, nd_array_matches_flat_fill)
{
    const int sizes[] = { 5, 7, 9 };
    Mat nd(3, sizes, CV_32FC2);
    RNGFast(31).fill(nd, RNG::NORMAL, 0, 1);
    Mat flat(1, (int)nd.total() * 2, CV_32FC1);
    RNGFast(31).fill(flat, RNG::NORMAL, 0, 1);
    EXPECT_EQ(0, cvtest::norm(flat, Mat(nd).reshape(1, 1), NORM_INF));
}

TEST(Core_RNGFast, invalid_arguments_throw)
{
    RNGFast rng(1);
    Mat f(4, 4, CV_32FC1), d(4, 4, CV_64FC1), u(4, 4, CV_8UC1), i32(4, 4, CV_32SC1);
    EXPECT_THROW(rng.fill(f, RNG::UNIFORM, 1, 1), cv::Exception);
    EXPECT_THROW(rng.fill(f, RNG::UNIFORM, 2, 1), cv::Exception);
    EXPECT_THROW(rng.fill(f, RNG::UNIFORM, 0, std::numeric_limits<double>::infinity()), cv::Exception);
    EXPECT_THROW(rng.fill(f, RNG::UNIFORM, -3e38, 3e38), cv::Exception);
    EXPECT_THROW(rng.fill(f, RNG::NORMAL, 0, -1), cv::Exception);
    EXPECT_THROW(rng.fill(f, RNG::NORMAL, 1e300, 1), cv::Exception);
    EXPECT_THROW(rng.fill(u, RNG::NORMAL, 0, 1), cv::Exception);
    EXPECT_THROW(rng.fill(d, RNG::UNIFORM, 0, 1), cv::Exception);
    EXPECT_THROW(rng.fill(u, RNG::UNIFORM, 0.2, 0.4), cv::Exception);
    EXPECT_THROW(rng.fill(i32, RNG::UNIFORM, 5, 3), cv::Exception);
    EXPECT_THROW(rng.fill(f, 7, 0, 1), cv::Exception);
}

TEST(Core_RNGFast, empty_array_keeps_state)
{
    RNGFast a(5), b(5);
    Mat empty;
    a.fill(empty, RNG::UNIFORM, 0, 1);
    EXPECT_EQ(b.next(), a.next());
}

TEST(Core_RNGFast, uint8_range_is_flat_and_bytes_are_uniform)
{
    Mat m(1, 1 << 22, CV_8UC1);
    RNGFast(8).fill(m, RNG::UNIFORM, 0, 256);
    std::vector<double> h(256, 0.);
    for (int i = 0; i < (int)m.total(); i++)
        h[m.at<uchar>(i)]++;
    double chi2 = 0;
    const double e = (double)m.total() / 256;
    for (double x : h)
        chi2 += (x - e) * (x - e) / e;
    EXPECT_LT(chi2, 255 + 6 * std::sqrt(2. * 255));
    // Every bit of the stream is unbiased.
    for (int bit = 0; bit < 8; bit++)
    {
        double ones = 0;
        for (int i = 0; i < (int)m.total(); i++)
            ones += (m.at<uchar>(i) >> bit) & 1;
        EXPECT_NEAR(0.5, ones / m.total(), 6 * 0.5 / std::sqrt((double)m.total())) << "bit " << bit;
    }
}

}} // namespace
