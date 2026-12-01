#pragma once
#include "source_seed_assembly.hpp"
#include "compact_source.hpp"
#include "delta_direction.hpp"
#include "feature_major.hpp"
#include "l1_dense_selector.hpp"
namespace shm2d_detail {
// Named current full/nog entry only; frozen and unified Find defaults stay intact.
struct ScaleSource : CompactResponseSource {
  struct Cost {int level,cols,rows,angles,scales,points;size_t seeds;double ms;bool ok;};
  bool trace_cost=false;std::vector<Cost> costs;
  std::string capture_directory;size_t capture_call=0;
  void Capture(const LayerModel&lm,const SceneLayer&sl,const std::vector<double>&angles,const std::vector<double>&scales,const std::vector<std::vector<PackedFeature>>&bank,int stride,int step){
    if(stride!=2||step!=2||bank.empty()||scales.empty())throw std::runtime_error("source capture unsupported geometry");
    auto labels=NativeDirectionLabels(sl,enabled);auto dir=std::filesystem::u8path(capture_directory)/("source_"+std::to_string(capture_call++));
    if(std::filesystem::exists(dir))throw std::runtime_error("source capture requires fresh directory");std::filesystem::create_directories(dir);
    int na=(int(angles.size())+stride-1)/stride,ns=int(scales.size()),n=int(bank[0].size());
    std::ofstream meta(dir/"meta.tsv");meta<<"width\theight\tnx\tny\tna\tns\tn\n"<<labels.cols<<'\t'<<labels.rows<<'\t'<<(labels.cols-1)/2<<'\t'<<(labels.rows-1)/2<<'\t'<<na<<'\t'<<ns<<'\t'<<n<<'\n';
    std::ofstream level(dir/"level.txt");level<<lm.level;std::ofstream raw(dir/"labels.bin",std::ios::binary);for(int y=0;y<labels.rows;++y)raw.write((const char*)labels.ptr(y),labels.cols);
    std::ofstream index(dir/"angles.tsv");index<<"slot\tai\tangle\n"<<std::setprecision(17);
    for(int a=0;a<na;++a){int ai=a*stride;index<<a<<'\t'<<ai<<'\t'<<angles[ai]<<'\n';
      std::ofstream points(dir/("points_"+std::to_string(a)+".bin"),std::ios::binary);
      std::ofstream bins(dir/("bins_"+std::to_string(a)+".bin"),std::ios::binary);
      std::ofstream sizes(dir/("scales_"+std::to_string(a)+".bin"),std::ios::binary);
      for(int s=0;s<ns;++s){if(int(bank[ai*ns+s].size())!=n)throw std::runtime_error("capture bank size");for(auto&f:bank[ai*ns+s]){if(f.w!=1)throw std::runtime_error("capture weights");float v[]={f.x,f.y,f.dx,f.dy};int b=NativeRow::bin(f.dx,f.dy);points.write((const char*)v,sizeof(v));bins.write((const char*)&b,sizeof(b));}sizes.write((const char*)&scales[s],sizeof(double));}
      if(!points||!bins||!sizes)throw std::runtime_error("capture write failed");}
    if(!meta||!raw||!index||!level)throw std::runtime_error("capture write failed");
  }
  bool Generate(const LayerModel&lm,const SceneLayer&sl,const std::vector<double>&angles,const std::vector<double>&scales,const std::vector<std::vector<PackedFeature>>&bank,int stride,int step,int cap,double gate,int par,std::vector<RankedPose>&seeds) override {
    if(!capture_directory.empty())Capture(lm,sl,angles,scales,bank,stride,step);
    if(!trace_cost)return GenerateImpl(lm,sl,angles,scales,bank,stride,step,cap,gate,par,seeds);
    auto begin=std::chrono::steady_clock::now();size_t initial=seeds.size();
    bool ok=GenerateImpl(lm,sl,angles,scales,bank,stride,step,cap,gate,par,seeds);
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
    costs.push_back({lm.level,sl.gx.cols,sl.gx.rows,int((angles.size()+stride-1)/stride),int(scales.size()),bank.empty()?0:int(bank[0].size()),seeds.size()-initial,ms,ok});return ok;
  }
  bool peak_blocks=false;
  bool direction_maps=false;
  bool feature_major=false;
  bool point_executor=false; // ZR145: owner-configured equivalent execution only.
  bool l1_dense_selector_enabled=false; // Armed by the session's L2 profile only.
  size_t l1_dense_rebuilds=0;
  size_t direction_budget=size_t(32)*1024*1024;
  delta_direction::Stats direction_stats;
  size_t calls=0,planes_scored=0;
  void ResetStatistics() override {calls=planes_scored=l1_dense_rebuilds=0;direction_stats={};}

  bool GenerateImpl(const LayerModel& lm, const SceneLayer& sl,
                const std::vector<double>& angles, const std::vector<double>& scales,
                const std::vector<std::vector<PackedFeature>>& bank,
                int stride, int step, int cap, double gate, int par,
                std::vector<RankedPose>& seeds) {
    ++calls;
    if(scales.size()==1 && scales[0]==1) return CompactResponseSource::Generate(lm,sl,angles,scales,bank,stride,step,cap,gate,par,seeds);
    // Same eligibility and fallback as the frozen source. Scale is not enabled.
    if (scales.empty() || bank.size()!=angles.size()*scales.size() || !compact_responses || !integer_peaks || step != 2 || stride != 2 ||
        soft_rel != .05 || angle_mode_ratio != 1 || sl.mag.empty() ||
        sl.ux.empty() || sl.uy.empty() || bank.empty()) return false;
    for (const auto& points : bank)
      for (const auto& point : points)
        if (point.w != 1) return false;

    auto labels = NativeDirectionLabels(sl, enabled);
    auto field = NativeStream::field(labels);
    const auto* delta_plan=delta_enabled&&compact_coordinates?delta.Lookup(labels,angles,scales,bank,stride):nullptr;
    const auto* geo=geometry_enabled&&compact_coordinates?geometry.Lookup(field,angles,scales,bank,stride):nullptr;
    G231::Field maps;if(G231::enabled&&compact_coordinates)maps.Build(field);
    delta_direction::Field contributions;bool mapped=false;
    if(direction_maps&&delta_plan){mapped=contributions.Build(field,direction_budget);if(mapped){++direction_stats.builds;direction_stats.peak_bytes=std::max(direction_stats.peak_bytes,contributions.bytes);}else ++direction_stats.fallbacks;}
    const int na = (int(angles.size()) + stride - 1) / stride;
    const int nx = (labels.cols - 1) / 2, ny = (labels.rows - 1) / 2;
    const int ns=int(scales.size());
    std::vector<std::vector<RankedPose>> planes(na*ns);
    planes_scored+=na*ns;
    // One immutable exact threshold table per source invocation, shared by angles.
    const integer_peak::Table peak_table(integer_peaks ? int(bank[0].size()) : 0);
    if(maps.valid)G231::stats.planes+=na*ns;
    auto consume=[&](int k,const std::vector<short>&scores){
      int ai = (k/ns) * stride, si=k%ns, bi=ai*ns+si;
      auto peaks = integer_peaks
          ? compact_response::peaks(scores, nx, ny, int(bank[bi].size()), peak_table, nullptr, peak_blocks)
          : compact_response::original_peaks(scores, nx, ny, int(bank[bi].size()));
      for (int idx : peaks) {
        RankedPose r;
        r.col_i = 1 + 2 * (idx % nx);
        r.row_i = 1 + 2 * (idx / nx);
        r.angle_i = ai;
        r.scale_i = si;
        r.pose.col = r.col_i;
        r.pose.row = r.row_i;
        r.pose.angle_deg = angles[ai];
        r.pose.scale = scales[si];
        r.score = double(scores[idx]) / (4. * bank[bi].size());
        planes[k].push_back(r);
      }
    };
    const bool select_dense=l1_dense_selector_enabled&&lm.level==1&&mapped&&feature_major&&point_executor;
    std::vector<size_t> dense_rebuilds(select_dense?na:0);
    if(delta_plan){
      #pragma omp parallel for schedule(dynamic,1) num_threads(4)
      for(int a=0;a<na;++a){auto scores=mapped?(feature_major?shm2d_detail::feature_major::Row(contributions,delta_plan->plans[a][0],point_executor):delta_direction::Row(contributions,delta_plan->plans[a][0])):G238::Row(field,delta_plan->plans[a][0]);consume(a*ns,scores);
        for(int s=1;s<ns;++s){if(select_dense&&l1_dense_selector::PreferDense(*delta_plan,a,s)){
          std::fill(scores.begin(),scores.end(),short(0));
          shm2d_detail::feature_major::Apply(contributions,delta_plan->plans[a][s].points,scores,false,nx,ny,true);
          ++dense_rebuilds[a];
        }else if(mapped){if(feature_major)shm2d_detail::feature_major::Apply(contributions,delta_plan->deltas[a][s].remove,scores,true,nx,ny,point_executor);else delta_direction::Apply(contributions,delta_plan->deltas[a][s].remove,scores,true,nx,ny);if(feature_major)shm2d_detail::feature_major::Apply(contributions,delta_plan->deltas[a][s].add,scores,false,nx,ny,point_executor);else delta_direction::Apply(contributions,delta_plan->deltas[a][s].add,scores,false,nx,ny);}else{delta_plan->Apply(field,delta_plan->deltas[a][s].remove,scores,true);delta_plan->Apply(field,delta_plan->deltas[a][s].add,scores,false);}consume(a*ns+s,scores);}}
    }else{
      #pragma omp parallel for schedule(dynamic,1) num_threads(4)
      for(int k=0;k<na*ns;++k){int ai=(k/ns)*stride,si=k%ns,bi=ai*ns+si;
        auto scores=geo?G238::Row(field,(*geo)[k]):(maps.valid?compact_response::row_direction_maps(maps,bank[bi]):(compact_coordinates?compact_response::row_compact_coordinates(field,bank[bi]):compact_response::row(field,bank[bi])));consume(k,scores);}
    }
    for(auto count:dense_rebuilds)l1_dense_rebuilds+=count;
    if (linear_seed_assembly && SHF::source_seed_assembly::Try(planes,seeds,nx,ny,stride,ns)) return true;
    for (auto& plane : planes) seeds.insert(seeds.end(), plane.begin(), plane.end());
    std::sort(seeds.begin(), seeds.end(), [](const RankedPose& a, const RankedPose& b) {
      if (a.row_i != b.row_i) return a.row_i < b.row_i;
      if (a.col_i != b.col_i) return a.col_i < b.col_i;
      if(a.angle_i!=b.angle_i)return a.angle_i < b.angle_i;
      return a.scale_i < b.scale_i;
    });
    return true;
  }
};

}
