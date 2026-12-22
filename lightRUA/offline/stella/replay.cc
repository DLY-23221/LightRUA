// Replay only. Input: JPEG paths named by sample number, timestamps on stdin.
#include <stella_vslam/config.h>
#include <stella_vslam/system.h>
#include <stella_vslam/publish/frame_publisher.h>
#include <stella_vslam/publish/map_publisher.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <spdlog/spdlog.h>

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const bool query = std::string(argv[1]) == "query";
    if (!query && std::string(argv[1]) != "build") return 2;
    spdlog::set_level(spdlog::level::warn);
    auto cfg = std::make_shared<stella_vslam::config>(argv[2]);
    stella_vslam::system slam(cfg, argv[3]);
    if (query && !slam.load_map_database(argv[4])) return 3;
    slam.startup(!query);
    if (query) slam.disable_mapping_module();
    cv::Mat mask(432, 768, CV_8U, cv::Scalar(255));
    mask.colRange(550, mask.cols).setTo(0);
    double timestamp;
    size_t i = 0;
    int status = 0;
    while (std::cin >> timestamp) {
        cv::Mat frame = cv::imread(std::to_string(i) + ".jpg", cv::IMREAD_GRAYSCALE);
        if (frame.empty()) {status = 4; break;}
        cv::resize(frame, frame, mask.size());
        auto start = std::chrono::steady_clock::now();
        auto pose = slam.feed_monocular_frame(frame, timestamp, mask);
        auto elapsed = std::chrono::steady_clock::now() - start;
        bool ok = pose && pose->allFinite() &&
                  slam.get_frame_publisher()->get_tracking_state() == "Tracking";
        std::cout << "FRAME " << i++ << " " << ok << " "
                  << std::chrono::duration<double,std::milli>(elapsed).count();
        if (ok) std::cout << " " << pose->block<3,1>(0,3).transpose();
        std::cout << std::endl;
    }
    std::vector<std::shared_ptr<stella_vslam::data::keyframe>> keyframes;
    auto count = slam.get_map_publisher()->get_keyframes(keyframes);
    std::cout << "KEYFRAMES " << count << std::endl;
    if (!query && count >= 2 && !slam.save_map_database(argv[4])) status = 5;
    slam.shutdown();
    return status;
}
