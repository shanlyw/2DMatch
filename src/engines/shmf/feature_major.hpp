#pragma once
#include "delta_direction.hpp"
#include "point_executor.hpp"
namespace shm2d_detail { namespace feature_major {
using Field=delta_direction::Field;
inline void ApplyOriginal(const Field&field,const std::vector<G238::Feature>&points,std::vector<short>&sum,bool subtract,int nx,int ny){
 // Preserve the whole existing path for non-affine or nonregular sample tables.
 for(const auto&p:points)if(!p.regular||!p.fast_y){shm2d_detail::delta_direction::Apply(field,points,sum,subtract,nx,ny);return;}
 for(const auto&p:points){
  if(p.lo>=p.hi)continue;
  int first=std::max(0,int(std::ceil(-double(p.yoff)/2)));
  int end=std::min(ny,int(std::floor((double(field.height)-3-p.yoff)/2))+1);
  if(first>=end)continue;
  const signed char*base=field.values[p.d][p.first&1].data();
  size_t offset=size_t(1+2*first+p.yoff)*field.pitch+p.first/2;
  short*dst=sum.data()+size_t(first)*nx;
  for(int gy=first;gy<end;++gy,offset+=size_t(2)*field.pitch,dst+=nx){int gx=p.lo;const signed char*src=base+offset;
   for(;gx+16<=p.hi;gx+=16){auto b=_mm_loadu_si128((const __m128i*)(src+gx-p.lo));auto v=_mm256_cvtepi8_epi16(b),old=_mm256_loadu_si256((const __m256i*)(dst+gx));_mm256_storeu_si256((__m256i*)(dst+gx),subtract?_mm256_sub_epi16(old,v):_mm256_add_epi16(old,v));}
   for(;gx<p.hi;++gx)dst[gx]+=short((subtract?-1:1)*src[gx-p.lo]);
  }
 }
}
// Explicit source/session choice; never process-global or based on image identity.
inline void Apply(const Field&field,const std::vector<G238::Feature>&points,std::vector<short>&sum,bool subtract,int nx,int ny,bool point_executor=false){
 if(!point_executor){ApplyOriginal(field,points,sum,subtract,nx,ny);return;}
 shm2d_detail::point_executor::FieldShape shape{field.width,field.height,field.pitch};
 if(subtract)shm2d_detail::point_executor::Mixed<true,false>(field,shape,points,sum,nx,ny);
 else shm2d_detail::point_executor::Mixed<false,false>(field,shape,points,sum,nx,ny);
}
inline std::vector<short> Row(const Field&f,const G238::ScorePlan&p,bool point_executor=false){std::vector<short>sum(size_t(p.nx)*p.ny);feature_major::Apply(f,p.points,sum,false,p.nx,p.ny,point_executor);return sum;}
}}
