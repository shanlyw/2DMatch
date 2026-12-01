#pragma once
#include <shm2d/match.hpp>
#include <opencv2/core.hpp>
#include <memory>
#include <string>
#include <vector>

struct DemoOptions {
    bool nog = true;
    bool retryIfEmpty = true; // Internal: allow a shallower global search after an empty first pass.
    bool finalOverlap=true;double overlapLimit=.5;int symmetryPeriod=360;
    double overlapAngle=5;
    int numMatches=64,vendorLevels=0;double maxOverlap=.5,greediness=.75;
    bool l2=false,l1DenseSelector=true;
    bool localDirectionProbe=false; // JR07 experimental; only active with L2.
    std::string sourceCapture; // JR26 CLI diagnostic only, empty by default.
    bool stageTrace=false; // JR15 diagnostic clocks only, default OFF.
    double angleMin = -180, angleMax = 180;
    double minScale = 1, maxScale = 1, scaleStep = .05;
    double minScore = .8;
    int warmup = 0, repeats = 1;
    cv::Rect searchRoi;
};
struct DemoModelInfo {
    int width = 0, height = 0, startLevel = 0, searchPoints = 0;
    double prepareMs = 0;
    std::vector<double> directionFamilies;
    std::vector<cv::Point2d> points; // relative to the cropped template image center
};
struct DemoDetection { double x=0, y=0, angle=0, scale=1, score=0; };
// Offline diagnostic only: target is a reference pose, never a search prior.
struct DemoDirectionProbe {std::string id;DemoDetection returned,target;};
struct DemoSourceCost {int level,cols,rows,angles,scales,points;size_t seeds;double ms;bool ok;};
struct DemoSample {
    std::vector<DemoSourceCost> sourceCosts;
    double searchTopMs=0,searchPropMs=0,searchVerifyMs=0;
    int searchPasses=0,searchRetries=0,searchStart=-1,searchSecondary=-1;
    bool warm=false,fresh=false;double ms=0;
    double stageSessionMs=0,stagePostMs=0,stageDedupMs=0,stageAutoMs=0;
    double stagePrepMs=0,stageFindMs=0,stageEdgesMs=0,stageIcpMs=0,stageGradMs=0;
    size_t bankBuilds=0,bankHits=0,deltaBuilds=0,deltaHits=0,allocations=0,reuses=0,l1Rebuilds=0;
    int directionProbes=0,directionChanges=0;
};
struct DemoMatches {
    std::vector<DemoDetection> detections;
    std::vector<double> times,warmupTimes;
    std::vector<DemoSample> samples;
    double firstFrameMs=0,totalJobMs=0;
    double medianMs=0, minMs=0, maxMs=0, templateMaintenanceMs=0;
    int startLevel=-1, retryLevel=-1, passes=0;
    bool searchBudgetLimited=false;
    size_t deltaPlans=0;
    bool freshGradients=false,modelCacheReused=true;
    size_t beforeOverlap=0,overlapRemoved=0;
    bool vendor=false;double externalPreparationMs=0;
};
class ShmfModel {
public:
    ShmfModel();
    ~ShmfModel();
    DemoModelInfo build(const cv::Mat& croppedTemplate, const shm2d::ModelOptions& options);
    DemoMatches match(const cv::Mat& scene, const DemoOptions& options);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
