#pragma once
#include "delta.hpp"
namespace G242 {
struct Stats{size_t requests=0,hits=0,builds=0,fallbacks=0,evictions=0,bytes=0,peak=0,entries=0,construction_attempts=0,budget_rejections=0,rejected_hits=0,negative_entries=0;double build_ms=0;};
inline size_t Payload(const G241::Owner&o){size_t b=sizeof(o)+o.plans.capacity()*sizeof(std::vector<G238::ScorePlan>)+o.deltas.capacity()*sizeof(std::vector<G241::Delta>);
 for(auto&a:o.plans){b+=a.capacity()*sizeof(G238::ScorePlan);for(auto&p:a)b+=p.Payload();}
 for(auto&a:o.deltas){b+=a.capacity()*sizeof(G241::Delta);for(auto&d:a)for(auto*v:{&d.remove,&d.add}){b+=v->capacity()*sizeof(G238::Feature);for(auto&p:*v)b+=(p.xt.capacity()+p.yt.capacity())*sizeof(int);}}return b;
}
class Cache{
 struct Entry{std::vector<uint32_t>key;std::unique_ptr<G241::Owner>owner;size_t bytes=0,tick=0;};
 size_t limit_,count_,tick_=0;std::vector<std::unique_ptr<Entry>>entries_;Stats stats_;
 static void Push(std::vector<uint32_t>&k,float f){uint32_t b;std::memcpy(&b,&f,4);k.push_back(b);}
 static void Push(std::vector<uint32_t>&k,double f){uint64_t b;std::memcpy(&b,&f,8);k.push_back(uint32_t(b));k.push_back(uint32_t(b>>32));}
 void Evict(){auto i=std::min_element(entries_.begin(),entries_.end(),[](auto&a,auto&b){return a->tick<b->tick;});stats_.bytes-=(*i)->bytes;entries_.erase(i);++stats_.evictions;}
 void Store(std::unique_ptr<Entry>e){
  while(!entries_.empty()&&(entries_.size()>=count_||stats_.bytes+e->bytes>limit_))Evict();
  e->tick=++tick_;size_t bytes=e->bytes;entries_.push_back(std::move(e));stats_.bytes+=bytes;stats_.peak=std::max(stats_.peak,stats_.bytes);
 }
public:
 explicit Cache(size_t limit=size_t(64)*1024*1024,size_t count=4):limit_(limit),count_(std::min(count,size_t(4))){entries_.reserve(count_);}
 Cache(const Cache&)=delete;Cache&operator=(const Cache&)=delete;
 Stats Inspect()const{auto r=stats_;r.entries=entries_.size();for(auto&e:entries_)r.negative_entries+=!e->owner;return r;}
 void Close(){entries_.clear();stats_.bytes=0;}
 void SetLimit(size_t limit){Close();limit_=limit;}
 const G241::Owner*Lookup(const cv::Mat&labels,const std::vector<double>&angles,const std::vector<double>&scales,const std::vector<std::vector<SHF::PackedFeature>>&bank,int stride){
  ++stats_.requests;auto bad=[&]()->const G241::Owner*{++stats_.fallbacks;return nullptr;};
  if(stride<=0||scales.size()<2||angles.empty()||bank.size()!=angles.size()*scales.size()||!count_||labels.cols<3||labels.rows<3||labels.cols>32768||labels.rows>32768||labels.type()!=CV_8UC1||std::fegetround()!=FE_TONEAREST||(_mm_getcsr()&0xe040))return bad();
  size_t ns=scales.size(),na=(angles.size()+stride-1)/stride,n=bank[0].size(),points=0;
  if(n>8191)return bad();for(double a:angles)if(!std::isfinite(a))return bad();for(double s:scales)if(!std::isfinite(s)||s<=0)return bad();
  for(size_t a=0;a<angles.size();a+=stride)for(size_t s=0;s<ns;++s){auto&p=bank[a*ns+s];if(p.size()!=n)return bad();points+=p.size();for(auto&f:p)if(f.w!=1||!std::isfinite(f.x)||!std::isfinite(f.y)||!std::isfinite(f.dx)||!std::isfinite(f.dy)||std::abs(double(f.x))>1048576||std::abs(double(f.y))>1048576)return bad();}
  size_t words=10+2*(angles.size()+scales.size())+na*ns+5*points;if(limit_<sizeof(Entry)||words>(limit_-sizeof(Entry))/4)return bad();
  std::vector<uint32_t>key;key.reserve(words);for(int v:{245,1,labels.cols,labels.rows,stride,int(angles.size()),int(scales.size()),std::fegetround(),int(_mm_getcsr()&0xe040),0})key.push_back(uint32_t(v));
  for(double a:angles)Push(key,a);for(double s:scales)Push(key,s);for(size_t a=0;a<angles.size();a+=stride)for(size_t s=0;s<ns;++s){auto&p=bank[a*ns+s];key.push_back(uint32_t(p.size()));for(auto&f:p){Push(key,f.x);Push(key,f.y);Push(key,f.dx);Push(key,f.dy);Push(key,f.w);}}
  if(key.capacity()>(limit_-sizeof(Entry))/4)return bad();
  for(auto&e:entries_)if(e->key==key){e->tick=++tick_;if(!e->owner){++stats_.rejected_hits;return bad();}++stats_.hits;return e->owner.get();}
  auto begin=std::chrono::steady_clock::now();std::unique_ptr<Entry>e;++stats_.construction_attempts;
  try{G235::Input input;input.labels=labels;input.nx=(labels.cols-1)/2;input.ny=(labels.rows-1)/2;input.ns=int(ns);input.n=int(n);input.bank.reserve(na);
   for(size_t a=0;a<angles.size();a+=stride){input.bank.emplace_back();input.bank.back().reserve(ns);for(size_t s=0;s<ns;++s)input.bank.back().push_back(bank[a*ns+s]);}
   e=std::make_unique<Entry>();e->key=std::move(key);e->owner=std::make_unique<G241::Owner>(input);e->bytes=sizeof(Entry)+e->key.capacity()*4+Payload(*e->owner);
  }catch(const std::bad_alloc&){stats_.build_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();return bad();}
  stats_.build_ms+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
  if(e->bytes>limit_){++stats_.budget_rejections;e->owner.reset();e->bytes=sizeof(Entry)+e->key.capacity()*4;if(e->bytes<=limit_)Store(std::move(e));return bad();}
  auto*r=e->owner.get();Store(std::move(e));++stats_.builds;return r;
 }
};
}
