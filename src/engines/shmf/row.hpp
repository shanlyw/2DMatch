#pragma once
#include <opencv2/core.hpp>
#include "shf/score_scalar.hpp"
#include <immintrin.h>
#include <vector>
#include <cmath>
#include <algorithm>
namespace NativeRow {
static constexpr int lut[16]={4,4,1,0,0,0,-1,-4,-4,-4,-1,0,0,0,1,4};
inline int bin(float x,float y){return int(std::floor(std::atan2(double(y),double(x))*8/3.14159265358979323846+.5))&15;}
inline int sample(int anchor,float f,bool body){return body?int(std::floor((float(anchor)+f)+.5f)):int(std::floor(double(anchor)+double(f)+.5));}
using Responses=std::vector<std::vector<int>>;
inline Responses responses(const cv::Mat&labels){Responses out(16,std::vector<int>(labels.rows*labels.cols));
 for(int b=0;b<16;++b)for(int y=1;y<labels.rows-1;++y)for(int x=1;x<labels.cols-1;++x){int s=labels.at<unsigned char>(y,x);if(s!=255)out[b][y*labels.cols+x]=lut[(s-b)&15];}return out;}
inline std::vector<int> scalar(const cv::Mat&labels,const std::vector<SHF::PackedFeature>&p){int nx=(labels.cols-1)/2,ny=(labels.rows-1)/2,n=int(p.size()),body=n/8*8;std::vector<int> out(nx*ny),tb(n);for(int i=0;i<n;++i)tb[i]=bin(p[i].dx,p[i].dy);
 for(int gy=0;gy<ny;++gy)for(int gx=0;gx<nx;++gx){int total=0;for(int i=0;i<n;++i){int x=sample(1+2*gx,p[i].x,i<body),y=sample(1+2*gy,p[i].y,i<body);if(x>=1&&y>=1&&x<labels.cols-1&&y<labels.rows-1){int b=labels.at<unsigned char>(y,x);if(b!=255)total+=lut[(b-tb[i])&15];}}out[gy*nx+gx]=total;}return out;}
inline std::vector<int> row(const Responses&response,int width,int height,const std::vector<SHF::PackedFeature>&p){int nx=(width-1)/2,ny=(height-1)/2,n=int(p.size()),body=n/8*8;std::vector<int>out(nx*ny),xt(n*nx),yt(n*ny),tb(n);
 for(int i=0;i<n;++i){tb[i]=bin(p[i].dx,p[i].dy);for(int gx=0;gx<nx;++gx){int x=sample(1+2*gx,p[i].x,i<body);xt[i*nx+gx]=(x>=1&&x<width-1)?x:0;}for(int gy=0;gy<ny;++gy){int y=sample(1+2*gy,p[i].y,i<body);yt[i*ny+gy]=(y>=1&&y<height-1)?y:-1;}}
 for(int gy=0;gy<ny;++gy){int* dst=out.data()+gy*nx;for(int i=0;i<n;++i){int y=yt[i*ny+gy];if(y<0)continue;const int*src=response[tb[i]].data()+y*width;const int*x=xt.data()+i*nx;int gx=0;
  for(;gx+8<=nx;gx+=8){__m256i index=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x+gx));__m256i v=_mm256_i32gather_epi32(src,index,4);__m256i s=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst+gx));_mm256_storeu_si256(reinterpret_cast<__m256i*>(dst+gx),_mm256_add_epi32(s,v));}
  for(;gx<nx;++gx)dst[gx]+=src[x[gx]];
 }}return out;}
inline std::vector<int> peaks(const std::vector<int>&scores,int nx,int ny,int n){std::vector<int>out;if(!n)return out;for(int y=0;y<ny;++y)for(int x=0;x<nx;++x){double f=double(scores[y*nx+x])/(4.*n);if(f<.45)continue;int best=scores[y*nx+x];for(int yy=std::max(0,y-1);yy<=std::min(ny-1,y+1);++yy)for(int xx=std::max(0,x-1);xx<=std::min(nx-1,x+1);++xx)best=std::max(best,scores[yy*nx+xx]);if(f+1e-15<double(best)/(4.*n)*.95)continue;out.push_back(y*nx+x);}return out;}
}
