#include "v2_runtime.hpp"
#include <iomanip>
#include <windows.h>
#include <memory>
// G100: timing dense vs soft=0.05 native; full/nog × 4 arms; ordered_ms.
struct Setup : BenchFrameSetup {
  double gate;bool disable_ub=false;
  explicit Setup(double g) : gate(g) {}
  void Bind(const ModelPyramid&, SceneContext&, SearchOptions& s) override { s.final_min_score = gate;if(disable_ub)s.use_byte_dir_ub_prefilter=false; }
};
#include "stream.hpp"
struct NativeSource:TopCandidateSource{
 double soft_rel=.05,angle_mode_ratio=1;
 bool Generate(const LayerModel&,const SceneLayer&sl,const std::vector<double>&angles,const std::vector<double>&scales,const std::vector<std::vector<PackedFeature>>&bank,int stride,int step,int,double,int,std::vector<RankedPose>&seeds)override{
  if(scales.size()!=1||scales[0]!=1||step!=2||stride!=2||soft_rel!=.05||angle_mode_ratio!=1||sl.mag.empty()||sl.ux.empty()||sl.uy.empty()||bank.empty())return false;
  for(const auto&p:bank)for(const auto&f:p)if(f.w!=1)return false;
  cv::Mat labels(sl.gx.size(),CV_8U,cv::Scalar(255));for(int y=1;y<labels.rows-1;++y)for(int x=1;x<labels.cols-1;++x)if(sl.mag.at<float>(y,x)>0)labels.at<unsigned char>(y,x)=NativeRow::bin(sl.ux.at<float>(y,x),sl.uy.at<float>(y,x));
  auto field=NativeStream::field(labels);int na=(int(angles.size())+stride-1)/stride,nx=(labels.cols-1)/2,ny=(labels.rows-1)/2;std::vector<std::vector<RankedPose>>planes(na);
 #pragma omp parallel for schedule(dynamic,1) num_threads(4)
  for(int k=0;k<na;++k){int ai=k*stride;auto scores=NativeStream::row(field,bank[ai]);auto peaks=NativeRow::peaks(scores,nx,ny,int(bank[ai].size()));for(int idx:peaks){RankedPose r;r.col_i=1+2*(idx%nx);r.row_i=1+2*(idx/nx);r.angle_i=ai;r.scale_i=0;r.pose.col=r.col_i;r.pose.row=r.row_i;r.pose.angle_deg=angles[ai];r.pose.scale=1;r.score=double(scores[idx])/(4.*bank[ai].size());planes[k].push_back(r);}}
  for(auto&p:planes)seeds.insert(seeds.end(),p.begin(),p.end());std::sort(seeds.begin(),seeds.end(),[](const RankedPose&a,const RankedPose&b){if(a.row_i!=b.row_i)return a.row_i<b.row_i;if(a.col_i!=b.col_i)return a.col_i<b.col_i;return a.angle_i<b.angle_i;});return true;
 }
};
