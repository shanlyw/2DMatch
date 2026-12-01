#pragma once
#include "row.hpp"
namespace NativeStream {
struct Field{int width=0,height=0,pitch=0;std::vector<unsigned char> phase[2];};
inline Field field(const cv::Mat&labels){Field f;f.width=labels.cols;f.height=labels.rows;f.pitch=(f.width+1)/2+32;for(auto&a:f.phase)a.assign(size_t(f.pitch)*f.height,255);for(int y=0;y<f.height;++y)for(int x=0;x<f.width;++x)f.phase[x&1][y*f.pitch+x/2]=labels.at<unsigned char>(y,x);return f;}
inline std::vector<int> row(const Field&field,const std::vector<SHF::PackedFeature>&p){int width=field.width,height=field.height,nx=(width-1)/2,ny=(height-1)/2,n=int(p.size()),body=n/8*8;std::vector<int>out(nx*ny);if(nx==0||ny==0||n==0)return out;if(n>8191)throw std::runtime_error("short range unsupported");
 std::vector<int>xt(n*nx),yt(n*ny),lo(n,nx),hi(n,0),tb(n);std::vector<char> regular(n,1);std::vector<short> sum(nx*ny);
 for(int i=0;i<n;++i){tb[i]=NativeRow::bin(p[i].dx,p[i].dy);for(int gx=0;gx<nx;++gx){int x=NativeRow::sample(1+2*gx,p[i].x,i<body);bool valid=x>=1&&x<width-1;xt[i*nx+gx]=valid?x:0;if(valid){lo[i]=std::min(lo[i],gx);hi[i]=gx+1;}}for(int gx=lo[i];gx<hi[i];++gx)if(xt[i*nx+gx]!=xt[i*nx+lo[i]]+2*(gx-lo[i]))regular[i]=0;for(int gy=0;gy<ny;++gy){int y=NativeRow::sample(1+2*gy,p[i].y,i<body);yt[i*ny+gy]=(y>=1&&y<height-1)?y:-1;}}
 const __m128i lut=_mm_setr_epi8(4,4,1,0,0,0,-1,-4,-4,-4,-1,0,0,0,1,4),mask=_mm_set1_epi8(15),invalid=_mm_set1_epi8(-1);
 for(int gy=0;gy<ny;++gy){short*dst=sum.data()+gy*nx;for(int i=0;i<n;++i){int y=yt[i*ny+gy];if(y<0||lo[i]>=hi[i])continue;int gx=lo[i];
  if(regular[i]){int first=xt[i*nx+lo[i]],phase=first&1;const unsigned char*src=field.phase[phase].data()+y*field.pitch+first/2;__m128i direction=_mm_set1_epi8(char(tb[i]));
   for(;gx+16<=hi[i];gx+=16){__m128i b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(src+gx-lo[i]));__m128i idx=_mm_and_si128(_mm_sub_epi8(b,direction),mask);__m128i value=_mm_andnot_si128(_mm_cmpeq_epi8(b,invalid),_mm_shuffle_epi8(lut,idx));__m256i v=_mm256_cvtepi8_epi16(value);__m256i s=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst+gx));_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+gx),_mm256_add_epi16(s,v));}
   for(;gx<hi[i];++gx){int b=src[gx-lo[i]];if(b!=255)dst[gx]+=short(NativeRow::lut[(b-tb[i])&15]);}
  }else{for(;gx<hi[i];++gx){int x=xt[i*nx+gx];if(!x)continue;int b=field.phase[x&1][y*field.pitch+x/2];if(b!=255)dst[gx]+=short(NativeRow::lut[(b-tb[i])&15]);}}
 }}for(size_t i=0;i<out.size();++i)out[i]=sum[i];return out;}
}
