#pragma once
#include "compact_axis.hpp"
#include <cfenv>
#include <cstring>
namespace G238 {
struct Feature {
 int lo=0,hi=0,first=0,d=0,yoff=0;bool regular=true,fast_y=false;
 std::vector<int>xt,yt;
};
struct ScorePlan {
 int w,h,nx,ny,n;std::vector<Feature>points;
 ScorePlan(const NativeStream::Field&field,const std::vector<SHF::PackedFeature>&p):w(field.width),h(field.height),nx((w-1)/2),ny((h-1)/2),n(int(p.size())){
  if(n>8191)throw std::runtime_error("short capacity");int body=n/8*8;points.reserve(n);
  for(int i=0;i<n;++i){Feature f;f.lo=nx;f.d=NativeRow::bin(p[i].dx,p[i].dy);int off=0;
   if(shm2d_detail::compact_axis::axis_offset(p[i].x,nx,off)){f.lo=std::max(0,std::min(nx,int(std::ceil(-double(off)/2))));f.hi=std::max(0,std::min(nx,int(std::floor((double(w)-3-off)/2))+1));f.first=1+2*f.lo+off;}
   else {f.xt.resize(nx);for(int gx=0;gx<nx;++gx){int x=NativeRow::sample(1+2*gx,p[i].x,i<body);bool valid=x>=1&&x<w-1;f.xt[gx]=valid?x:0;if(valid){f.lo=std::min(f.lo,gx);f.hi=gx+1;}}if(f.lo<f.hi)f.first=f.xt[f.lo];for(int gx=f.lo;gx<f.hi;++gx)if(f.xt[gx]!=f.first+2*(gx-f.lo))f.regular=false;}
   if(shm2d_detail::compact_axis::axis_offset(p[i].y,ny,off)){f.fast_y=true;f.yoff=off;}else{f.yt.resize(ny);for(int gy=0;gy<ny;++gy){int y=NativeRow::sample(1+2*gy,p[i].y,i<body);f.yt[gy]=(y>=1&&y<h-1)?y:-1;}}
   points.push_back(std::move(f));
  }
 }
 size_t Payload()const{size_t v=points.capacity()*sizeof(Feature);for(auto&p:points)v+=(p.xt.capacity()+p.yt.capacity())*sizeof(int);return v;}
};
inline std::vector<short> Row(const NativeStream::Field&field,const ScorePlan&plan){
 int nx=plan.nx,ny=plan.ny;std::vector<short>sum(size_t(nx)*ny);
 const __m128i lut=_mm_setr_epi8(4,4,1,0,0,0,-1,-4,-4,-4,-1,0,0,0,1,4),mask=_mm_set1_epi8(15),invalid=_mm_set1_epi8(-1);
 for(int gy=0;gy<ny;++gy){short*dst=sum.data()+gy*nx;for(auto&p:plan.points){int y=p.fast_y?1+2*gy+p.yoff:p.yt[gy];if(y<1||y>=plan.h-1||p.lo>=p.hi)continue;int gx=p.lo;
  if(p.regular){const uchar*src=field.phase[p.first&1].data()+y*field.pitch+p.first/2;__m128i direction=_mm_set1_epi8(char(p.d));
   for(;gx+16<=p.hi;gx+=16){__m128i b=_mm_loadu_si128((const __m128i*)(src+gx-p.lo));__m128i idx=_mm_and_si128(_mm_sub_epi8(b,direction),mask);__m128i v=_mm_andnot_si128(_mm_cmpeq_epi8(b,invalid),_mm_shuffle_epi8(lut,idx));__m256i value=_mm256_cvtepi8_epi16(v);__m256i old=_mm256_loadu_si256((const __m256i*)(dst+gx));_mm256_storeu_si256((__m256i*)(dst+gx),_mm256_add_epi16(old,value));}
   for(;gx<p.hi;++gx){int b=src[gx-p.lo];if(b!=255)dst[gx]+=short(NativeRow::lut[(b-p.d)&15]);}
  }else for(;gx<p.hi;++gx){int x=p.xt[gx];if(!x)continue;int b=field.phase[x&1][y*field.pitch+x/2];if(b!=255)dst[gx]+=short(NativeRow::lut[(b-p.d)&15]);}
 }}return sum;
}
struct CacheStats {size_t requests=0,hits=0,builds=0,fallbacks=0,evictions=0,bytes=0,peak=0,entries=0;};
class Cache {
 struct Entry{std::vector<uint32_t>key;std::vector<ScorePlan>plans;size_t bytes=0,tick=0;};
 size_t limit_,max_entries_,tick_=0;std::vector<std::unique_ptr<Entry>>entries_;CacheStats stats_;
 static void Push(std::vector<uint32_t>&k,float f){uint32_t v;std::memcpy(&v,&f,4);k.push_back(v);}
 static void Push(std::vector<uint32_t>&k,double d){uint64_t v;std::memcpy(&v,&d,8);k.push_back(uint32_t(v));k.push_back(uint32_t(v>>32));}
 void Evict(){auto it=std::min_element(entries_.begin(),entries_.end(),[](const auto&a,const auto&b){return a->tick<b->tick;});stats_.bytes-=(*it)->bytes;entries_.erase(it);++stats_.evictions;}
public:
 explicit Cache(size_t limit=size_t(64)*1024*1024,size_t entries=4):limit_(limit),max_entries_(entries){}
 Cache(const Cache&)=delete;Cache&operator=(const Cache&)=delete;
 CacheStats Inspect()const{auto s=stats_;s.entries=entries_.size();return s;}
 void Close(){entries_.clear();stats_.bytes=0;}
 const std::vector<ScorePlan>*Lookup(const NativeStream::Field&field,const std::vector<double>&angles,const std::vector<double>&scales,const std::vector<std::vector<SHF::PackedFeature>>&bank,int stride){
  ++stats_.requests;if(stride<=0||scales.empty()||bank.size()!=angles.size()*scales.size()||!max_entries_){++stats_.fallbacks;return nullptr;}
  size_t na=(angles.size()+stride-1)/stride,ns=scales.size(),points=0;for(size_t a=0;a<angles.size();a+=stride)for(size_t s=0;s<ns;++s)points+=bank[a*ns+s].size();
  size_t words=10+2*(angles.size()+scales.size())+na*ns+5*points;
  if(words>limit_/sizeof(uint32_t)){++stats_.fallbacks;return nullptr;}
  std::vector<uint32_t>key;key.reserve(words);for(int v:{238,1,field.width,field.height,stride,int(angles.size()),int(scales.size()),std::fegetround(),int(_mm_getcsr()&0xe040),0})key.push_back(uint32_t(v));
  for(double x:angles)Push(key,x);for(double x:scales)Push(key,x);
  for(size_t a=0;a<angles.size();a+=stride)for(size_t s=0;s<ns;++s){auto&p=bank[a*ns+s];key.push_back(uint32_t(p.size()));for(auto&f:p){Push(key,f.x);Push(key,f.y);Push(key,f.dx);Push(key,f.dy);Push(key,f.w);}}
  for(auto&e:entries_)if(e->key==key){++stats_.hits;e->tick=++tick_;return &e->plans;}
  auto e=std::make_unique<Entry>();e->key=std::move(key);e->plans.reserve(na*ns);
  for(size_t a=0;a<angles.size();a+=stride)for(size_t s=0;s<ns;++s)e->plans.emplace_back(field,bank[a*ns+s]);
  e->bytes=e->key.capacity()*sizeof(uint32_t)+e->plans.capacity()*sizeof(ScorePlan);for(auto&p:e->plans)e->bytes+=p.Payload();
  if(e->bytes>limit_){++stats_.fallbacks;return nullptr;}
  while(!entries_.empty()&&(entries_.size()>=max_entries_||stats_.bytes+e->bytes>limit_))Evict();
  e->tick=++tick_;stats_.bytes+=e->bytes;stats_.peak=std::max(stats_.peak,stats_.bytes);++stats_.builds;entries_.push_back(std::move(e));return &entries_.back()->plans;
 }
};

}
