// This file is part of OpenCV project.
// It is subject to the license terms in the LICENSE file found in the top-level directory
// of this distribution and at http://opencv.org/license.html
#include "perf_precomp.hpp"

#include "perf_camera.impl.hpp"

namespace opencv_test
{
using namespace perf;

typedef perf::TestBaseWithParam<std::string> VideoCapture_Reading;

const string bunny_files[] = {
    "highgui/video/big_buck_bunny.avi",
    "highgui/video/big_buck_bunny.mov",
    "highgui/video/big_buck_bunny.mp4",
#ifndef HAVE_MSMF
    // MPEG2 is not supported by Media Foundation yet
    // http://social.msdn.microsoft.com/Forums/en-US/mediafoundationdevelopment/thread/39a36231-8c01-40af-9af5-3c105d684429
    "highgui/video/big_buck_bunny.mpg",
#endif
    "highgui/video/big_buck_bunny.wmv"
};

PERF_TEST_P(VideoCapture_Reading, ReadFile, testing::ValuesIn(bunny_files) )
{
  string filename = getDataPath(GetParam());

  VideoCapture cap;

  TEST_CYCLE() cap.open(filename);

  SANITY_CHECK_NOTHING();
}

#ifdef HAVE_AVFOUNDATION
typedef perf::TestBaseWithParam<std::string> VideoCapture_AVFoundation;

PERF_TEST_P(VideoCapture_AVFoundation, Retrieve,
            testing::Values(std::string("BGR3"), std::string("BGRA")))
{
  const string filename = getDataPath("highgui/video/big_buck_bunny.mov");
  const string mode = GetParam();
  const int fourcc = VideoWriter::fourcc(mode[0], mode[1], mode[2], mode[3]);
  const int type = mode == "BGRA" ? CV_8UC4 : CV_8UC3;

  VideoCapture cap(filename, CAP_AVFOUNDATION);
  if (!cap.isOpened())
      throw SkipTestException("AVFoundation cannot open the video file");

  ASSERT_TRUE(cap.set(CAP_PROP_FOURCC, fourcc));
  ASSERT_TRUE(cap.set(CAP_PROP_ORIENTATION_AUTO, 0));

  Mat frame;
  declare.iterations(100);
  while (next())
  {
      // Grab a new frame outside the timer so that retrieval is measured
      // without decoding or reusing the cache from the same grab.
      if (!cap.grab())
      {
          cap.release();
          ASSERT_TRUE(cap.open(filename, CAP_AVFOUNDATION));
          ASSERT_TRUE(cap.set(CAP_PROP_FOURCC, fourcc));
          ASSERT_TRUE(cap.set(CAP_PROP_ORIENTATION_AUTO, 0));
          ASSERT_TRUE(cap.grab());
      }

      startTimer();
      bool ok = cap.retrieve(frame);
      stopTimer();
      ASSERT_TRUE(ok);
      ASSERT_FALSE(frame.empty());
      ASSERT_EQ(type, frame.type());
  }

  SANITY_CHECK_NOTHING();
}
#endif

} // namespace
