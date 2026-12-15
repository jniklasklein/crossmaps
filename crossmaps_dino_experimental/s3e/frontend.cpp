// Run from one robot's extracted directory. Each invocation owns its odometry and database.
#include <rtabmap/core/StereoCameraModel.h>
#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/Rtabmap.h>
#include <rtabmap/core/SensorData.h>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

int main() {
    using namespace rtabmap;
    if (std::filesystem::exists("map.db") || std::filesystem::exists("poses.tsv")) {
        std::cerr << "Use a fresh robot directory\n";
        return 1;
    }
    std::ifstream frames("frames.tsv");
    if (!frames) return 1;
    std::ofstream poses("poses.tsv");
    poses << std::setprecision(12);
    ParametersMap params;
    std::unique_ptr<Odometry> odom(Odometry::create(params));
    Rtabmap slam;
    slam.init(params, "map.db");
    long long stamp;
    int id = 0, tracked = 0;
    double fx, fy, cx, cy, baseline;
    while (frames >> stamp >> fx >> fy >> cx >> cy >> baseline) {
        const auto key = std::to_string(stamp);
        auto rgb = cv::imread(key + ".png", cv::IMREAD_COLOR);
        auto right = cv::imread(key + "-right.png", cv::IMREAD_GRAYSCALE);
        if (rgb.empty() || right.empty() || rgb.size() != right.size()) return 2;
        StereoCameraModel camera(fx, fy, cx, cy, baseline, CameraModel::opticalRotation(), rgb.size());
        SensorData data(rgb, right, camera, ++id, stamp * 1e-9);
        OdometryInfo info;
        auto pose = odom->process(data, &info);
        if (pose.isNull()) continue;
        if (!slam.process(data, pose, info.reg.covariance)) continue;
        auto localCamera = slam.getMapCorrection() * pose * camera.left().localTransform();
        poses << stamp;
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) poses << '\t' << localCamera(r,c);
        poses << '\n';
        ++tracked;
    }
    slam.close();
    return frames.eof() && poses.good() && tracked > 0 ? 0 : 3;
}
