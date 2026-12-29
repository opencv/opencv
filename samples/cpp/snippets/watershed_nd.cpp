// Marker-controlled watershed of a 3D volume with an exact mask.
#include <opencv2/imgproc.hpp>
#include <iostream>

int main()
{
    // A 4x5x6 volume with a ridge at x == 3 and a seed on each side of it.
    const int sz[] = {4, 5, 6};
    cv::Mat topography = cv::Mat::zeros(3, sz, CV_8U);
    for (int z = 0; z < sz[0]; z++)
        for (int y = 0; y < sz[1]; y++)
            topography.at<uchar>(z, y, 3) = 9;

    cv::Mat markers = cv::Mat::zeros(3, sz, CV_32S);
    markers.at<int>(1, 2, 0) = 1;
    markers.at<int>(1, 2, 5) = 2;

    // Voxels with a zero mask value are never labelled and never crossed.
    cv::Mat mask(3, sz, CV_8U, cv::Scalar(255));
    for (int y = 0; y < sz[1]; y++)
        for (int x = 0; x < sz[2]; x++)
            mask.at<uchar>(0, y, x) = 0;

    cv::Mat labels;
    cv::watershedND(topography, markers, labels, mask, 1);  // 1: the six face neighbours

    std::cout << "label at (1,2,1): " << labels.at<int>(1, 2, 1) << "\n"
              << "label at (1,2,4): " << labels.at<int>(1, 2, 4) << "\n"
              << "label at (0,2,1) (outside the mask): " << labels.at<int>(0, 2, 1) << std::endl;
    return 0;
}
