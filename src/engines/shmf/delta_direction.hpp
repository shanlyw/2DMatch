#pragma once
#include "geometry.hpp"
#include <array>
namespace shm2d_detail { namespace delta_direction {
struct Stats {size_t builds=0,fallbacks=0,peak_bytes=0;};
// Per invocation; never retains scene values between frames, never updates G231 globals.
struct Field {
 int width=0,height=0,pitch=0;
 std::array<std::array<std::vector<signed char>,2>,16> values;
 size_t bytes=0;
 bool Build(const NativeStream::Field&src,size_t limit){
  size_t cells=src.phase[0].size();if(cells!=src.phase[1].size()||cells>limit/32)return false;
  width=src.width;height=src.height;pitch=src.pitch;
  for(auto&d:values)for(auto&p:d)p.resize(cells);
  #pragma omp parallel for schedule(static) num_threads(4)
  for(int d=0;d<16;++d)for(int phase=0;phase<2;++phase)for(size_t i=0;i<cells;++i){unsigned int b=src.phase[phase][i];values[d][phase][i]=b==255?0:static_cast<signed char>(NativeRow::lut[(b-d)&15]);}
  for(auto&d:values)for(auto&p:d)bytes+=p.capacity();
  if(bytes>limit)throw std::runtime_error("direction map payload exceeds budget");return true;
 }
};
inline void Apply(const Field&field,const std::vector<G238::Feature>&points,std::vector<short>&sum,bool subtract,int nx,int ny){
 for(int gy=0;gy<ny;++gy){short*dst=sum.data()+size_t(gy)*nx;for(const auto&p:points){int y=p.fast_y?1+2*gy+p.yoff:p.yt[gy];if(y<1||y>=field.height-1||p.lo>=p.hi)continue;int gx=p.lo;
  if(p.regular){const signed char*src=field.values[p.d][p.first&1].data()+size_t(y)*field.pitch+p.first/2;
   for(;gx+16<=p.hi;gx+=16){auto b=_mm_loadu_si128((const __m128i*)(src+gx-p.lo));auto v=_mm256_cvtepi8_epi16(b),old=_mm256_loadu_si256((const __m256i*)(dst+gx));_mm256_storeu_si256((__m256i*)(dst+gx),subtract?_mm256_sub_epi16(old,v):_mm256_add_epi16(old,v));}
   for(;gx<p.hi;++gx)dst[gx]+=short((subtract?-1:1)*src[gx-p.lo]);
  }else for(;gx<p.hi;++gx){int x=p.xt[gx];if(!x)continue;dst[gx]+=short((subtract?-1:1)*field.values[p.d][x&1][size_t(y)*field.pitch+x/2]);}
 }}
}
inline std::vector<short> Row(const Field&field,const G238::ScorePlan&plan){std::vector<short>sum(size_t(plan.nx)*plan.ny);Apply(field,plan.points,sum,false,plan.nx,plan.ny);return sum;}
}}
