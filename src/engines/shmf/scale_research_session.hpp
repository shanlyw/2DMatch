#pragma once
#include "scale_source.hpp"
#include "scale_profile.hpp"
#include "shf/gray.hpp"
#include <atomic>
#include <functional>
#include "shf/transform_bank_cache.hpp"

namespace shm2d_detail {
struct CapacityStats {
 size_t bytes=0,peak_bytes=0,allocations=0,reuses=0,fallbacks=0;
};

// App wrapper API, not a change to the unified Find ABI/defaults.
// A session owns model caches and optional gradient capacity; never scene values.
// Configure CV/OMP/process flags once, as in match.cpp. Refinement and spare
// diagnostics are request-local; legacy entry points remain outside this contract.
class ScaleResearchSession {
 mutable std::atomic<bool> busy_{false};
 bool enabled_,poisoned_=false;
 bool wide_scale_fit_=true;
 size_t limit_;
 std::unique_ptr<SHF::GradientCapacityPool> pool_;
 CapacityStats last_;
 IcpTplEdgeCache cache_;
 V2ModelHold model_;
 ScaleSource source_;
 bool bank_enabled_;
 bool seed_parallel_enabled_=true;
 bool raw_layout_enabled_=true;
 bool peak_blocks_enabled_=true;
 bool direction_maps_enabled_=true;
 bool feature_major_enabled_=true;
 bool point_executor_enabled_=true; // ZR145 named scaled entry default.
 bool l2_search_enabled_=false;
 bool retry_if_empty_enabled_=true;
 bool last_budget_limited_=false;
 bool l1_dense_selector_enabled_=true; // Linked to L2, independently overridable.
 std::function<void(std::vector<Pred>&,SceneContext&)> result_transform_;
 SHF::transform_bank::Cache bank_;
 struct Lock {
  const ScaleResearchSession& s;
  explicit Lock(const ScaleResearchSession&v):s(v){bool expected=false;if(!s.busy_.compare_exchange_strong(expected,true))throw std::logic_error("match_session_busy");}
  Lock(const Lock&)=delete;
  ~Lock(){s.busy_.store(false);}
 };
 CapacityStats StatsUnlocked()const {
  if(!pool_)return last_;
  return {pool_->bytes(),pool_->peak(),pool_->allocations,pool_->reuses,pool_->fallbacks};
 }
 void Poison()noexcept {last_={};pool_.reset();poisoned_=true;}
 struct Frame {
  ScaleResearchSession&s;bool begun=false;
  explicit Frame(ScaleResearchSession&v):s(v){}
  Frame(const Frame&)=delete;
  void Bind(SceneContext&ctx){
   if(!s.pool_)return;
   if(begun)throw std::logic_error("match_frame_rebind");
   if(ctx.gradient_tile_min_pixels)throw std::logic_error("capacity_requires_dense_gradient");
   s.pool_->Begin();begun=true;ctx.capacity_pool=s.pool_.get();
  }
  void Finish(){if(!begun)return;begun=false;try{s.pool_->End();}catch(...){s.Poison();throw;}}
  ~Frame()noexcept{try{Finish();}catch(...){/* capacity dropped; next Match requires Close */}}
 };
 struct BindSetup:Setup {
  bool allow_retry=true;bool*limited=nullptr;
  Frame&frame;SHF::transform_bank::Cache* bank;double slo,shi,sstep;cv::Rect roi;bool seed_parallel,raw_layout,l2;
  const std::function<void(std::vector<Pred>&,SceneContext&)>& transform;
  BindSetup(double gate,Frame&f,SHF::transform_bank::Cache*b,double lo,double hi,double step,cv::Rect r,bool parallel,bool raw,bool use_l2,const std::function<void(std::vector<Pred>&,SceneContext&)>& fn):Setup(gate),frame(f),bank(b),slo(lo),shi(hi),sstep(step),roi(r),seed_parallel(parallel),raw_layout(raw),l2(use_l2),transform(fn){disable_ub=true;}
  void Bind(const ModelPyramid&m,SceneContext&ctx,SearchOptions&s)override{Setup::Bind(m,ctx,s);if(l2)s.start_level_override=2;if(!allow_retry){s.retry_shallow_max=0;if(limited)*limited=true;}s.packed_bank_cache=bank;s.scale_min=slo;s.scale_max=shi;s.scale_step=sstep;s.search_roi_l0=roi;s.parallel_source_seed_scores=seed_parallel&&(slo!=1||shi!=1);s.reuse_raw_feature_layout=raw_layout&&(slo!=1||shi!=1);frame.Bind(ctx);}
  void TransformResults(std::vector<Pred>&p,SceneContext&ctx)override{if(transform)transform(p,ctx);}
 };
public:
 // G318: the named scale entry keeps template-only banks by default. No scene
 // pixels, gradients, responses or previous-pose priors are stored in this cache.
 explicit ScaleResearchSession(bool reuse_gradient_capacity=true,size_t max_payload_bytes=size_t(512)*1024*1024,bool integer_peaks=true,bool compact_responses=true,bool bank_cache=true,size_t bank_payload_limit=size_t(32)*1024*1024):enabled_(reuse_gradient_capacity),limit_(max_payload_bytes),bank_enabled_(bank_cache),bank_(bank_payload_limit){source_.integer_peaks=integer_peaks;source_.compact_responses=compact_responses;}
 ScaleResearchSession(const ScaleResearchSession&)=delete;
 ScaleResearchSession&operator=(const ScaleResearchSession&)=delete;
 ~ScaleResearchSession()=default; // destroys capacity if caller does not explicitly Close

 // An empty ROI preserves the global-search behavior.  This is deliberately a
 // research-session argument rather than a unified Find default: callers that
 // use a previous pose must own their fallback-to-global policy.
 Run Match(const cv::Mat&tpl,const cv::Mat&scene,float lo,float hi,bool nog,double gate,V2Audit&audit,bool parallel_labels=true,double scale_lo=1,double scale_hi=1,double scale_step=.05,cv::Rect search_roi_l0={}){
  Lock lock(*this);
  // JR41: captured by value in run_v2 and read explicitly by ICP workers.
  RunFrameState request;
  const bool scaled=scale_lo!=1||scale_hi!=1;
  request.refinement={scaled,scaled,true,wide_scale_fit_?.05:.025,scale_lo,scale_hi};
  if(poisoned_)throw std::logic_error("match_capacity_poisoned_close_first");
  // Legacy run_v2's ICP fallback indexes ctx.layers[0] even after an invalid
  // scene. Reject before entering it; supported input math remains unchanged.
  if(DetectPixelFormat(tpl)==PixelFormat::Unsupported||DetectPixelFormat(scene)==PixelFormat::Unsupported){Run r;r.error="current ScaleResearchSession requires nonempty Gray8/Bgr8/Bgra8 images";return r;}
  if(enabled_&&!pool_){pool_=std::make_unique<SHF::GradientCapacityPool>(limit_);last_={};}
  source_.enabled=parallel_labels;source_.costs.clear();source_.capture_call=0;
  source_.point_executor=point_executor_enabled_&&(scale_lo!=1||scale_hi!=1);
  source_.l1_dense_selector_enabled=l2_search_enabled_&&l1_dense_selector_enabled_;
  source_.l1_dense_rebuilds=0;
  source_.feature_major=feature_major_enabled_&&(scale_lo!=1||scale_hi!=1);
  source_.direction_maps=direction_maps_enabled_&&(scale_lo!=1||scale_hi!=1);
  source_.direction_stats={};
  source_.peak_blocks=peak_blocks_enabled_&&(scale_lo!=1||scale_hi!=1);
  // Frame precedes run_v2's local context. Natural unwinding destroys every
  // gradient alias before Finish/its destructor returns capacity to this owner.
  Frame frame(*this);BindSetup setup(gate,frame,bank_enabled_?&bank_:nullptr,scale_lo,scale_hi,scale_step,search_roi_l0,seed_parallel_enabled_,raw_layout_enabled_,l2_search_enabled_,result_transform_);
  last_budget_limited_=false;setup.allow_retry=retry_if_empty_enabled_;setup.limited=&last_budget_limited_;
  auto r=run_v2(tpl,scene,lo,hi,true,0,true,AuditMode(nog),&audit,&cache_,&model_,
   false,false,kLocalSceneEdges,false,-1,kPackedChunkLayout,0,nullptr,0,
   false,false,false,false,&source_,false,false,false,&setup,&request);
  Deduplicate(r.preds);frame.Finish();return r;
 }
 // Called before preparing a freshly created session.
 void SetTemplateEdges(const SHF::ModelBuildOptions& options) {
  model_.edge_low=options.edge_low;
  model_.edge_high=options.edge_high;
  model_.min_contour_length=options.min_component_length_l0;
 }
 // Public switch controls RetryIfEmpty for every start level.
 void EnableRetryIfEmpty(bool enabled){Lock lock(*this);retry_if_empty_enabled_=enabled;}
 bool InspectBudgetLimited()const{Lock lock(*this);return last_budget_limited_;}
 void EnableSourceCapture(const std::string&directory){Lock lock(*this);source_.capture_directory=directory;}
 void EnableSourceTrace(bool enabled){Lock lock(*this);source_.trace_cost=enabled;}
 std::vector<ScaleSource::Cost> InspectSourceCosts()const{Lock lock(*this);return source_.costs;}
 // L2 remains opt-in. Direction confirmation, if used, stays in the caller.
 void EnableL2Search(bool enabled){Lock lock(*this);l2_search_enabled_=enabled;}
 // Runs under the Match lock; must not reenter this session or retain ctx aliases.
 void SetResultTransform(std::function<void(std::vector<Pred>&,SceneContext&)> fn){Lock lock(*this);result_transform_=std::move(fn);}
 // Preference defaults ON, but cannot arm without L2. Close keeps configuration.
 void EnableL1DenseSelector(bool enabled){Lock lock(*this);l1_dense_selector_enabled_=enabled;}
 size_t InspectL1DenseRebuilds()const{Lock lock(*this);return source_.l1_dense_rebuilds;}
 void EnableDelta(bool enabled){Lock lock(*this);source_.delta_enabled=enabled;if(!enabled)source_.delta.Close();}
 G242::Stats InspectDelta()const{Lock lock(*this);return source_.delta.Inspect();}
 G238::CacheStats InspectGeometry()const{Lock lock(*this);return source_.geometry.Inspect();}
 SHF::transform_bank::Stats InspectBank()const{Lock lock(*this);return bank_.Inspect();}
 CapacityStats Inspect()const{Lock lock(*this);return StatsUnlocked();}
 // Includes Mat release and pool metadata destruction. Keep it inside the
 // lifetime benchmark. A later Match recreates an empty pool; model caches stay.
 void CloseGradientCapacity(){
  Lock lock(*this);last_=StatsUnlocked();
  if(pool_){try{pool_->Close();}catch(...){Poison();throw;}pool_.reset();}
  last_.bytes=0;poisoned_=false;
 }
 struct ModelStats {double build_ms;int edge_fills;};
 ModelStats InspectModel()const{Lock lock(*this);return {model_.model_build_ms,cache_.fills};}
};
} // namespace shm2d_detail
