#pragma once
#include "delta.hpp"
namespace shm2d_detail { namespace l1_dense_selector {
// Exact work estimate from the existing sampling tables. No image values or GT.
inline uint64_t Visits(const std::vector<G238::Feature>&points,int nx,int ny,int height){
 uint64_t total=0;
 for(const auto&p:points){
  if(p.lo>=p.hi)continue;
  uint64_t xs=0,ys=0;
  if(p.regular)xs=p.hi-p.lo;else for(int x=p.lo;x<p.hi;++x)xs+=p.xt[x]!=0;
  if(p.fast_y){const int first=std::max(0,int(std::ceil(-double(p.yoff)/2)));const int end=std::min(ny,int(std::floor((double(height)-3-p.yoff)/2))+1);ys=std::max(0,end-first);}
  else for(int y=0;y<ny;++y)ys+=p.yt[y]>=1&&p.yt[y]<height-1;
  total+=xs*ys;
 }
 return total;
}
inline bool PreferDense(const G241::Owner&owner,int angle,int scale){
 return Visits(owner.plans[angle][scale].points,owner.nx,owner.ny,owner.h)<
  Visits(owner.deltas[angle][scale].remove,owner.nx,owner.ny,owner.h)+Visits(owner.deltas[angle][scale].add,owner.nx,owner.ny,owner.h);
}
}}
