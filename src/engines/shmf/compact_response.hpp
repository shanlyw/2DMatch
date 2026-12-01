#pragma once
#include "parallel_source.hpp"
#include <type_traits>

// G208/G209: retain the original short sum without an int image copy.
namespace shm2d_detail { namespace compact_response {
using NativeStream::Field;
using integer_peak::Table;
inline std::vector<short> row(const Field&field,const std::vector<SHF::PackedFeature>&p){int width=field.width,height=field.height,nx=(width-1)/2,ny=(height-1)/2,n=int(p.size()),body=n/8*8;std::vector<short>sum(nx*ny);if(nx==0||ny==0||n==0)return sum;if(n>8191)throw std::runtime_error("short range unsupported");
 std::vector<int>xt(n*nx),yt(n*ny),lo(n,nx),hi(n,0),tb(n);std::vector<char> regular(n,1);
 for(int i=0;i<n;++i){tb[i]=NativeRow::bin(p[i].dx,p[i].dy);for(int gx=0;gx<nx;++gx){int x=NativeRow::sample(1+2*gx,p[i].x,i<body);bool valid=x>=1&&x<width-1;xt[i*nx+gx]=valid?x:0;if(valid){lo[i]=std::min(lo[i],gx);hi[i]=gx+1;}}for(int gx=lo[i];gx<hi[i];++gx)if(xt[i*nx+gx]!=xt[i*nx+lo[i]]+2*(gx-lo[i]))regular[i]=0;for(int gy=0;gy<ny;++gy){int y=NativeRow::sample(1+2*gy,p[i].y,i<body);yt[i*ny+gy]=(y>=1&&y<height-1)?y:-1;}}
 const __m128i lut=_mm_setr_epi8(4,4,1,0,0,0,-1,-4,-4,-4,-1,0,0,0,1,4),mask=_mm_set1_epi8(15),invalid=_mm_set1_epi8(-1);
 for(int gy=0;gy<ny;++gy){short*dst=sum.data()+gy*nx;for(int i=0;i<n;++i){int y=yt[i*ny+gy];if(y<0||lo[i]>=hi[i])continue;int gx=lo[i];
  if(regular[i]){int first=xt[i*nx+lo[i]],phase=first&1;const unsigned char*src=field.phase[phase].data()+y*field.pitch+first/2;__m128i direction=_mm_set1_epi8(char(tb[i]));
   for(;gx+16<=hi[i];gx+=16){__m128i b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+gx-lo[i]));__m128i idx=_mm_and_si128(_mm_sub_epi8(b,direction),mask);__m128i value=_mm_andnot_si128(_mm_cmpeq_epi8(b,invalid),_mm_shuffle_epi8(lut,idx));__m256i v=_mm256_cvtepi8_epi16(value);__m256i s=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst+gx));_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+gx),_mm256_add_epi16(s,v));}
   for(;gx<hi[i];++gx){int b=src[gx-lo[i]];if(b!=255)dst[gx]+=short(NativeRow::lut[(b-tb[i])&15]);}
  }else{for(;gx<hi[i];++gx){int x=xt[i*nx+gx];if(!x)continue;int b=field.phase[x&1][y*field.pitch+x/2];if(b!=255)dst[gx]+=short(NativeRow::lut[(b-tb[i])&15]);}}
 }}return sum;}
template<class T> inline std::vector<int> peaks_reference(const std::vector<T>&scores,int nx,int ny,int n,const Table&t,bool*did_fallback=nullptr){
 if(did_fallback)*did_fallback=false;
 if(!t.Valid()||n!=t.n){if(did_fallback)*did_fallback=true;return NativeRow::peaks(std::vector<int>(scores.begin(),scores.end()),nx,ny,n);}
 std::vector<int>out;for(int y=0;y<ny;++y)for(int x=0;x<nx;++x){int s=scores[y*nx+x];if(s<t.minimum)continue;int best=s;for(int yy=std::max(0,y-1);yy<=std::min(ny-1,y+1);++yy)for(int xx=std::max(0,x-1);xx<=std::min(nx-1,x+1);++xx)best=std::max(best,int(scores[yy*nx+xx]));if(best>t.maximum){if(did_fallback)*did_fallback=true;return NativeRow::peaks(std::vector<int>(scores.begin(),scores.end()),nx,ny,n);}if(s<t.threshold[best])continue;out.push_back(y*nx+x);}return out;
}
template<class T> inline std::vector<int> original_peaks(const std::vector<T>&scores,int nx,int ny,int n){std::vector<int>out;if(!n)return out;for(int y=0;y<ny;++y)for(int x=0;x<nx;++x){double f=double(scores[y*nx+x])/(4.*n);if(f<.45)continue;int best=scores[y*nx+x];for(int yy=std::max(0,y-1);yy<=std::min(ny-1,y+1);++yy)for(int xx=std::max(0,x-1);xx<=std::min(nx-1,x+1);++xx)best=std::max(best,int(scores[yy*nx+xx]));if(f+1e-15<double(best)/(4.*n)*.95)continue;out.push_back(y*nx+x);}return out;}

template<class T> inline std::vector<int> peaks(const std::vector<T>&scores,int nx,int ny,int n,const Table&t,bool*did_fallback=nullptr,bool block_skip=false){
 if constexpr(!std::is_same<T,short>::value){return peaks_reference(scores,nx,ny,n,t,did_fallback);}else{
  if(!block_skip||!t.Valid()||n!=t.n||nx<16||t.minimum<1||t.minimum>32767)return peaks_reference(scores,nx,ny,n,t,did_fallback);
  if(did_fallback)*did_fallback=false;
  std::vector<int>out;const auto gate=_mm256_set1_epi16(short(t.minimum-1));
  auto accept=[&](int y,int x)->bool{
   int s=scores[y*nx+x];if(s<t.minimum)return true;int best=s;
   for(int yy=std::max(0,y-1);yy<=std::min(ny-1,y+1);++yy)for(int xx=std::max(0,x-1);xx<=std::min(nx-1,x+1);++xx)best=std::max(best,int(scores[yy*nx+xx]));
   if(best>t.maximum)return false;
   if(s>=t.threshold[best])out.push_back(y*nx+x);return true;
  };
  for(int y=0;y<ny;++y){int x=0;for(;x+16<=nx;x+=16){
   const auto values=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(scores.data()+size_t(y)*nx+x));
   unsigned bits=unsigned(_mm256_movemask_epi8(_mm256_cmpgt_epi16(values,gate)));
   while(bits){unsigned long bit;_BitScanForward(&bit,bits);int lane=int(bit/2);bits&=~(3u<<unsigned(lane*2));
    if(!accept(y,x+lane))return peaks_reference(scores,nx,ny,n,t,did_fallback);
   }
  }for(;x<nx;++x)if(!accept(y,x))return peaks_reference(scores,nx,ny,n,t,did_fallback);}
  return out;
 }
}

}}
