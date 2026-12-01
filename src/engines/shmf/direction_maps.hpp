#pragma once
#include "compact_axis.hpp"
#include <array>
namespace G231 {
inline bool enabled=false;
struct Stats {size_t builds=0,fallbacks=0,peak=0,planes=0;};
inline Stats stats;
struct Field {
 int width=0,height=0,pitch=0;bool valid=false;
 std::array<std::array<std::vector<signed char>,2>,16> values;
 bool Build(const NativeStream::Field&src,size_t limit=size_t(32)*1024*1024,bool parallel=true){
  valid=false;size_t cells=src.phase[0].size();
  if(cells!=src.phase[1].size()||cells>limit/32){++stats.fallbacks;return false;}
  width=src.width;height=src.height;pitch=src.pitch;
  for(auto&d:values)for(auto&p:d)p.resize(cells);
  auto fill=[&](int d){for(int phase=0;phase<2;++phase)for(size_t i=0;i<cells;++i){unsigned int b=src.phase[phase][i];values[d][phase][i]=b==255?0:static_cast<signed char>(NativeRow::lut[(b-d)&15]);}};
  if(parallel){
   #pragma omp parallel for schedule(static) num_threads(4)
   for(int d=0;d<16;++d)fill(d);
  }else for(int d=0;d<16;++d)fill(d);
  size_t bytes=0;for(auto&d:values)for(auto&p:d)bytes+=p.capacity();
  if(bytes>limit)throw std::runtime_error("map capacity exceeds bound");
  ++stats.builds;stats.peak=std::max(stats.peak,bytes);valid=true;return true;
 }
};
}
namespace shm2d_detail {namespace compact_response {
inline std::vector<short> row_direction_maps(const G231::Field&field,const std::vector<SHF::PackedFeature>&p){int width=field.width,height=field.height,nx=(width-1)/2,ny=(height-1)/2,n=int(p.size()),body=n/8*8;std::vector<short>sum(nx*ny);if(nx==0||ny==0||n==0)return sum;if(n>8191)throw std::runtime_error("short range unsupported");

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
  if(regular[i]){int start_x=first[i],phase=start_x&1;const signed char*src=field.values[tb[i]][phase].data()+y*field.pitch+start_x/2;__m128i direction=_mm_set1_epi8(char(tb[i]));
   for(;gx+16<=hi[i];gx+=16){__m128i b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+gx-lo[i]));__m128i value=b;__m256i v=_mm256_cvtepi8_epi16(value);__m256i s=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst+gx));_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+gx),_mm256_add_epi16(s,v));}
   for(;gx<hi[i];++gx){dst[gx]+=short(src[gx-lo[i]]);}
  }else{for(;gx<hi[i];++gx){int x=xt[i][gx];if(!x)continue;dst[gx]+=short(field.values[tb[i]][x&1][y*field.pitch+x/2]);}}
 }}return sum;}
}}
