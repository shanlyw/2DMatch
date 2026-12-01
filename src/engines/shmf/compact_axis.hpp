#pragma once
#include "compact_response.hpp"
#include <cmath>
#include <limits>
namespace shm2d_detail { namespace compact_axis {
// Conservative two-addition error bound. Guarded ranges avoid int overflow,
// float integer-anchor rounding, and double precision ambiguity at boundaries.
inline bool axis_offset(float f,int count,int&off){
 if(count<=0||count>524288||!std::isfinite(f)||std::abs(double(f))>1048576)return false;
 double z=double(f)+.5,base=std::floor(z),distance=std::min(z-base,base+1-z);
 float bound=float(double(2*count+1)+std::abs(double(f))+2);
 double ulp=double(std::nextafter(bound,std::numeric_limits<float>::infinity()))-bound;
 if(distance<=2*ulp)return false;
 off=int(base);return true;
}
}}
namespace shm2d_detail { namespace compact_response {
inline std::vector<short> row_compact_coordinates(const Field&field,const std::vector<SHF::PackedFeature>&p){int width=field.width,height=field.height,nx=(width-1)/2,ny=(height-1)/2,n=int(p.size()),body=n/8*8;std::vector<short>sum(nx*ny);if(nx==0||ny==0||n==0)return sum;if(n>8191)throw std::runtime_error("short range unsupported");

 std::vector<std::vector<int>> xt(n),yt(n);
 std::vector<int> lo(n,nx),hi(n,0),tb(n),first(n),yoff(n);
 std::vector<char> regular(n,1),fast_y(n,0);
 for(int i=0;i<n;++i){
  tb[i]=NativeRow::bin(p[i].dx,p[i].dy);
  int off=0;
  if(compact_axis::axis_offset(p[i].x,nx,off)){
   lo[i]=std::max(0,std::min(nx,int(std::ceil(-double(off)/2))));
   hi[i]=std::max(0,std::min(nx,int(std::floor((double(width)-3-off)/2))+1));
   first[i]=1+2*lo[i]+off;
  }else{
   xt[i].resize(nx);
   for(int gx=0;gx<nx;++gx){int x=NativeRow::sample(1+2*gx,p[i].x,i<body);bool valid=x>=1&&x<width-1;xt[i][gx]=valid?x:0;if(valid){lo[i]=std::min(lo[i],gx);hi[i]=gx+1;}}
   if(lo[i]<hi[i])first[i]=xt[i][lo[i]];
   for(int gx=lo[i];gx<hi[i];++gx)if(xt[i][gx]!=first[i]+2*(gx-lo[i]))regular[i]=0;
  }
  if(compact_axis::axis_offset(p[i].y,ny,off)){fast_y[i]=1;yoff[i]=off;}
  else{yt[i].resize(ny);for(int gy=0;gy<ny;++gy){int y=NativeRow::sample(1+2*gy,p[i].y,i<body);yt[i][gy]=(y>=1&&y<height-1)?y:-1;}}
 }
 const __m128i lut=_mm_setr_epi8(4,4,1,0,0,0,-1,-4,-4,-4,-1,0,0,0,1,4),mask=_mm_set1_epi8(15),invalid=_mm_set1_epi8(-1);
 for(int gy=0;gy<ny;++gy){short*dst=sum.data()+gy*nx;for(int i=0;i<n;++i){int y=fast_y[i]?1+2*gy+yoff[i]:yt[i][gy];if(y<1||y>=height-1||lo[i]>=hi[i])continue;int gx=lo[i];
  if(regular[i]){int start_x=first[i],phase=start_x&1;const unsigned char*src=field.phase[phase].data()+y*field.pitch+start_x/2;__m128i direction=_mm_set1_epi8(char(tb[i]));
   for(;gx+16<=hi[i];gx+=16){__m128i b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+gx-lo[i]));__m128i idx=_mm_and_si128(_mm_sub_epi8(b,direction),mask);__m128i value=_mm_andnot_si128(_mm_cmpeq_epi8(b,invalid),_mm_shuffle_epi8(lut,idx));__m256i v=_mm256_cvtepi8_epi16(value);__m256i s=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst+gx));_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+gx),_mm256_add_epi16(s,v));}
   for(;gx<hi[i];++gx){int b=src[gx-lo[i]];if(b!=255)dst[gx]+=short(NativeRow::lut[(b-tb[i])&15]);}
  }else{for(;gx<hi[i];++gx){int x=xt[i][gx];if(!x)continue;int b=field.phase[x&1][y*field.pitch+x/2];if(b!=255)dst[gx]+=short(NativeRow::lut[(b-tb[i])&15]);}}
 }}return sum;}
}}
