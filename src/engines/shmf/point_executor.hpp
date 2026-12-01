#pragma once
#include "delta_direction.hpp"
#include <stdexcept>
namespace shm2d_detail {namespace point_executor {
using Maps=delta_direction::Field;
struct FieldShape{int width,height,pitch;};
inline void Check(bool ok,const char*message){if(!ok)throw std::runtime_error(message);}
struct ExecOp {
 uint64_t src=0;uint32_t dst=0,rows=0,width=0,map=0;const G238::Feature*slow=nullptr;
};
static_assert(sizeof(ExecOp)==32,"fixed operation layout");
inline bool MakeRegular(const FieldShape&f,const G238::Feature&p,int nx,int ny,ExecOp&o){
 if(p.lo>=p.hi)return false;int first=std::max(0,int(std::ceil(-double(p.yoff)/2))),end=std::min(ny,int(std::floor((double(f.height)-3-p.yoff)/2))+1);if(first>=end)return false;
 o.src=size_t(1+2*first+p.yoff)*f.pitch+p.first/2;o.dst=uint32_t(size_t(first)*nx+p.lo);o.rows=end-first;o.width=p.hi-p.lo;o.map=uint32_t(p.d*2+(p.first&1));return true;
}
template<bool Sub,bool Audit> inline void Rect(const Maps&f,const ExecOp&o,std::vector<short>&sum,int nx){
 const auto&values=f.values[o.map/2][o.map&1];
 if constexpr(Audit){Check(o.rows>0&&o.width>0&&o.map<32,"bad op");Check(o.src+(o.rows-1)*uint64_t(2*f.pitch)+o.width<=values.size(),"compiled source allocation");Check(o.dst+(o.rows-1)*uint64_t(nx)+o.width<=sum.size(),"compiled sum allocation");Check(o.src%f.pitch+o.width<=uint64_t(f.pitch)&&o.dst%nx+o.width<=uint32_t(nx),"compiled row extent");}
 for(uint32_t row=0;row<o.rows;++row){const signed char*src=values.data()+o.src+uint64_t(row)*(2*f.pitch);short*dst=sum.data()+o.dst+uint64_t(row)*nx;uint32_t x=0;
  for(;x+16<=o.width;x+=16){auto a=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+x))),v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst+x));_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+x),Sub?_mm256_sub_epi16(v,a):_mm256_add_epi16(v,a));}
  for(;x<o.width;++x)dst[x]+=short((Sub?-1:1)*src[x]);
 }
}
template<bool Sub,bool Audit> inline void SlowPoint(const Maps&f,const G238::Feature&p,std::vector<short>&sum,int nx,int ny){
 for(int gy=0;gy<ny;++gy){int y=p.fast_y?1+2*gy+p.yoff:p.yt[gy];if(y<1||y>=f.height-1||p.lo>=p.hi)continue;short*dst=sum.data()+size_t(gy)*nx;int gx=p.lo;
  if(p.regular){const auto&values=f.values[p.d][p.first&1];const signed char*src=values.data()+size_t(y)*f.pitch+p.first/2;
   if constexpr(Audit)Check(size_t(y)*f.pitch+p.first/2+(p.hi-p.lo)<=values.size()&&p.lo>=0&&p.hi<=nx,"slow regular extent");
   for(;gx+16<=p.hi;gx+=16){auto a=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+gx-p.lo))),v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst+gx));_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+gx),Sub?_mm256_sub_epi16(v,a):_mm256_add_epi16(v,a));}
   for(;gx<p.hi;++gx)dst[gx]+=short((Sub?-1:1)*src[gx-p.lo]);
  }else for(;gx<p.hi;++gx){int x=p.xt[gx];if(!x)continue;if constexpr(Audit)Check(x>=1&&x<f.width-1&&gx>=0&&gx<nx,"slow table address");dst[gx]+=short((Sub?-1:1)*f.values[p.d][x&1][size_t(y)*f.pitch+x/2]);}
 }
}
template<bool Sub,bool Audit> void Mixed(const Maps&f,const FieldShape&field,const std::vector<G238::Feature>&points,std::vector<short>&sum,int nx,int ny){
 for(auto&p:points){if(p.regular&&p.fast_y){ExecOp op;if(MakeRegular(field,p,nx,ny,op))Rect<Sub,Audit>(f,op,sum,nx);}else SlowPoint<Sub,Audit>(f,p,sum,nx,ny);}
}

}}
