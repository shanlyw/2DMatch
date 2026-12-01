// Keep Qt headers/macros out of the legacy engine translation unit.
#include "ShmfModel.h"
#include "scale_research_session.hpp"
#include "v2_runtime.hpp"
#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <set>
#include <map>
#include "DirectionConfirm.h"
#include "OverlapFilter.h"

struct ShmfModel::Impl {
    cv::Mat tpl;
    ModelPyramid model;std::vector<FeaturePoint> spare;std::vector<double> families;
    std::vector<cv::Point2f> overlapFootprint;
    double modelBuildStamp=0;
    std::unique_ptr<shm2d_detail::ScaleResearchSession> session;
};
ShmfModel::ShmfModel():impl_(std::make_unique<Impl>()) {
}
ShmfModel::~ShmfModel()=default;
DemoModelInfo ShmfModel::build(const cv::Mat& tpl, const shm2d::ModelOptions& options) {
    if(tpl.empty()||tpl.type()!=CV_8UC1)throw std::runtime_error("Template must be a nonempty Gray8 image.");
    auto begin=Clock::now();
    SHF::ModelBuildOptions bo;
    bo.max_levels=4;bo.point_budget=64;bo.verify_point_budget=128;
    bo.edge_low=options.edge_low;bo.edge_high=options.edge_high;bo.min_component_length_l0=options.min_contour_length;bo.min_start_side=0;
    auto built=SHF::BuildModel(tpl,bo);
    if(!built.model.valid||built.model.layers.empty())
        throw std::runtime_error("Model build failed: "+built.model.message+". Try a clearer or larger template ROI.");
    auto densebo=bo;densebo.verify_point_budget=1000000;auto dense=SHF::BuildModel(tpl,densebo);
    if(!dense.model.valid)throw std::runtime_error("Dense direction model failed.");
    auto families=demo_direction::families(dense.model.layers[built.model.start_level].verify_features);
    std::set<std::pair<double,double>> used;for(auto&p:built.model.layers[0].verify_features)used.insert({p.x,p.y});
    std::vector<FeaturePoint> spare;for(auto&p:dense.model.layers[0].verify_features)if(!used.count({p.x,p.y}))spare.push_back(p);
    auto session=std::make_unique<shm2d_detail::ScaleResearchSession>();
    session->SetTemplateEdges(bo);
    session->EnableDelta(true); // Same scale-delta setting as the frozen named entry.
    // Materialize the existing wrapper's template/ICP cache at modeling time.
    // This neutral scene is NOT a previous-frame pose prior, and is never reused.
    cv::Mat neutral(64,64,CV_8UC1,cv::Scalar(40));
    V2Audit audit;
    auto primed=session->Match(tpl,neutral,-180,180,true,.5,audit,true,1,1,.05);
    if(!primed.ok)throw std::runtime_error("Template cache preparation failed: "+primed.error);
    impl_->modelBuildStamp=session->InspectModel().build_ms;impl_->tpl=tpl.clone();impl_->session=std::move(session);
    DemoModelInfo info;info.width=tpl.cols;info.height=tpl.rows;info.startLevel=built.model.start_level;
    info.searchPoints=int(built.model.layers[0].search_features.size());
    for(const auto& p:built.model.layers[0].verify_features)info.points.emplace_back(p.x,p.y);
    info.directionFamilies=families;impl_->model=std::move(built.model);impl_->spare=std::move(spare);impl_->families=std::move(families);
    impl_->overlapFootprint=demo_overlap::footprint(tpl);
    info.prepareMs=ms_between(begin,Clock::now());return info;
}
DemoMatches ShmfModel::match(const cv::Mat& scene,const DemoOptions& o) {
    if(!impl_->session)throw std::runtime_error("Build a template first.");
    if(scene.empty()||scene.type()!=CV_8UC1)throw std::runtime_error("Scene must be Gray8.");
    if(!(o.angleMax>o.angleMin&&o.angleMax-o.angleMin<=360.00001))throw std::runtime_error("Angle range must be greater than zero and at most 360 degrees.");
    // JR43: comparisons alone do not reject NaN; reject before touching a session.
    if(!std::isfinite(o.minScale)||!std::isfinite(o.maxScale)||
       !std::isfinite(o.scaleStep)||!std::isfinite(o.minScore))
        throw std::runtime_error("Scale and score parameters must be finite.");
    if(o.minScale<=0||o.minScale>o.maxScale||o.scaleStep<=0||o.minScore<0||o.minScore>1||o.repeats<1||o.repeats>20||o.warmup<0||o.warmup>10)
        throw std::runtime_error("Invalid matching parameters.");
    if(o.l2&&!o.nog)throw std::runtime_error("L2 plus direction confirmation requires nog.");
    if(!o.sourceCapture.empty()&&(o.warmup||o.repeats!=1))throw std::runtime_error("Source capture requires one untimed fresh call");
    impl_->session->EnableRetryIfEmpty(o.retryIfEmpty);impl_->session->EnableSourceCapture(o.sourceCapture);impl_->session->EnableSourceTrace(o.stageTrace);impl_->session->EnableL2Search(o.l2);impl_->session->EnableL1DenseSelector(o.l1DenseSelector);
    demo_direction::Stats direction;
    double stageDedup=0,stageAuto=0;
    if(o.l2)impl_->session->SetResultTransform([&](std::vector<Pred>&v,SceneContext&ctx){
      auto t=o.stageTrace?Clock::now():Clock::time_point{};
      shm2d_detail::Deduplicate(v);
      if(o.stageTrace){auto end=Clock::now();stageDedup+=ms_between(t,end);t=end;}
      direction=demo_direction::confirm(v,ctx,impl_->model,impl_->spare,impl_->families,std::min(.5,o.minScore),o.angleMin,o.angleMax,4,o.localDirectionProbe);
      if(o.stageTrace){auto end=Clock::now();stageAuto+=ms_between(t,end);t=end;}
    });
    else impl_->session->SetResultTransform({});
    // Remove references to stack-local request/options even if Match throws.
    struct ClearTransform {shm2d_detail::ScaleResearchSession&s;~ClearTransform(){s.SetResultTransform({});}} clear{*impl_->session};
    DemoMatches out;auto jobBegin=Clock::now();
    for(int rep=-o.warmup;rep<o.repeats;++rep){
        direction={};stageDedup=stageAuto=0;auto bank0=impl_->session->InspectBank();auto delta0=impl_->session->InspectDelta();auto cap0=impl_->session->Inspect();
        V2Audit audit;auto begin=Clock::now();
        auto r=impl_->session->Match(impl_->tpl,scene,float(o.angleMin),float(o.angleMax),o.nog,std::min(.5,o.minScore),audit,true,o.minScale,o.maxScale,o.scaleStep,o.searchRoi);
        auto sessionEnd=o.stageTrace?Clock::now():Clock::time_point{};
        if(!r.ok)throw std::runtime_error(r.error);
        out.searchBudgetLimited=impl_->session->InspectBudgetLimited();
        std::vector<DemoDetection> found;
        for(const auto& p:r.preds){
            if(p.score<o.minScore)continue;
            if(o.angleMax-o.angleMin<360){
                const double midpoint=(o.angleMin+o.angleMax)*.5;
                if(std::abs(std::remainder(p.ang-midpoint,360.))>(o.angleMax-o.angleMin)*.5+1e-6)continue;
            }
            if((o.minScale!=.5 || o.maxScale!=1.5) &&
               (p.scale<o.minScale-1e-8 || p.scale>o.maxScale+1e-8))continue;
            if(!o.searchRoi.empty()&&(p.col<o.searchRoi.x||p.row<o.searchRoi.y||p.col>=o.searchRoi.x+o.searchRoi.width||p.row>=o.searchRoi.y+o.searchRoi.height))continue;
            found.push_back({p.col,p.row,p.ang,p.scale,p.score});
        }
        std::stable_sort(found.begin(),found.end(),[](const auto&a,const auto&b){return a.score>b.score;});
        out.beforeOverlap=found.size();out.overlapRemoved=demo_overlap::apply(found,impl_->overlapFootprint,o.finalOverlap?o.overlapLimit:1.,o.symmetryPeriod,o.overlapAngle);
        const double elapsed=ms_between(begin,Clock::now());
        if(rep==-o.warmup)out.firstFrameMs=elapsed;
        auto bank1=impl_->session->InspectBank();auto delta1=impl_->session->InspectDelta();auto cap1=impl_->session->Inspect();
        DemoSample sample;sample.warm=rep<0;sample.fresh=audit.grad_cold_at_start;sample.ms=elapsed;
        if(o.stageTrace){sample.stageSessionMs=ms_between(begin,sessionEnd);sample.stagePostMs=elapsed-sample.stageSessionMs;
          sample.stageDedupMs=stageDedup;sample.stageAutoMs=stageAuto;
          sample.searchTopMs=audit.search_stats.ms_top;sample.searchPropMs=audit.search_stats.ms_prop;sample.searchVerifyMs=audit.search_stats.ms_verify;
          sample.searchPasses=audit.search_stats.n_start_passes;sample.searchRetries=audit.search_stats.n_empty_retries;sample.searchStart=audit.search_stats.start_level_primary;sample.searchSecondary=audit.search_stats.start_level_secondary;
          for(auto &c:impl_->session->InspectSourceCosts())sample.sourceCosts.push_back({c.level,c.cols,c.rows,c.angles,c.scales,c.points,c.seeds,c.ms,c.ok});
          sample.stagePrepMs=audit.prep_ms;sample.stageFindMs=audit.find_ms;sample.stageEdgesMs=audit.edges_ms;sample.stageIcpMs=audit.icp_verify_ms;sample.stageGradMs=audit.grad_ms;}
        sample.bankBuilds=bank1.builds-bank0.builds;sample.bankHits=bank1.hits-bank0.hits;
        sample.deltaBuilds=delta1.builds-delta0.builds;sample.deltaHits=delta1.hits-delta0.hits;
        sample.allocations=cap1.allocations-cap0.allocations;sample.reuses=cap1.reuses-cap0.reuses;
        sample.l1Rebuilds=impl_->session->InspectL1DenseRebuilds();sample.directionProbes=direction.auto_probes;sample.directionChanges=direction.changed;out.samples.push_back(sample);
        if(rep<0)out.warmupTimes.push_back(elapsed);
        if(!audit.grad_cold_at_start)throw std::runtime_error("Unexpected reused scene gradients.");
        if(rep>=0){out.times.push_back(elapsed);out.detections=std::move(found);out.templateMaintenanceMs=std::max(out.templateMaintenanceMs,r.model_ms);}
        out.modelCacheReused=out.modelCacheReused && impl_->session->InspectModel().build_ms==impl_->modelBuildStamp;out.startLevel=audit.search_stats.start_level_primary;out.retryLevel=audit.search_stats.start_level_secondary;
        out.passes=audit.search_stats.n_start_passes;out.freshGradients=audit.grad_cold_at_start;
    }
    auto sorted=out.times;std::sort(sorted.begin(),sorted.end());
    out.medianMs=sorted.size()%2?sorted[sorted.size()/2]:(sorted[sorted.size()/2-1]+sorted[sorted.size()/2])*.5;
    out.minMs=sorted.front();out.maxMs=sorted.back();auto delta=impl_->session->InspectDelta();out.deltaPlans=delta.hits+delta.builds;out.totalJobMs=ms_between(jobBegin,Clock::now());return out;
}


