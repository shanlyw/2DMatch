#pragma once
#include "shf/score_scalar.hpp"
#include <memory>
#include <cstring>
#include <stdexcept>
#include <algorithm>
namespace SHF { namespace transform_bank {
struct Bundle {
 std::vector<uint64_t> key;
 std::vector<std::vector<SHF::PackedFeature>> bank;
 std::vector<SHF::PackedFeatureLayout> layouts;
 double W=0;
 size_t Bytes()const{
  size_t n=sizeof(*this)+key.capacity()*sizeof(uint64_t)+bank.capacity()*sizeof(bank[0])+layouts.capacity()*sizeof(layouts[0]);
  for(auto&p:bank)n+=p.capacity()*sizeof(p[0]);
  for(auto&p:layouts)n+=p.chunks.capacity()*sizeof(SHF::PackedFeatureChunk8)+p.tail.capacity()*sizeof(SHF::PackedFeature);
  return n;
 }
};
struct Stats {size_t bytes=0,peak=0,hits=0,misses=0,builds=0,layout_builds=0,evictions=0,fallbacks=0;};
class Cache {
 struct Entry {std::shared_ptr<const Bundle> value;size_t tick=0;};
 std::vector<Entry> entries_;size_t limit_,cap_,tick_=0;Stats s_;
 static uint64_t bits(double x){uint64_t v;std::memcpy(&v,&x,8);return v;}
 size_t Bytes()const{size_t n=entries_.capacity()*sizeof(Entry);for(auto&e:entries_)n+=e.value->Bytes();return n;}
 void Update(){s_.bytes=Bytes();s_.peak=std::max(s_.peak,s_.bytes);}
public:
 explicit Cache(size_t limit=32*size_t(1024)*1024,size_t cap=4):limit_(limit),cap_(std::min(size_t(4),cap)){}
 Stats Inspect()const{return s_;}
 void Close(){std::vector<Entry>().swap(entries_);s_.bytes=0;}
 std::shared_ptr<const Bundle> Acquire(int level,const std::vector<SHF::FeaturePoint>&p,const std::vector<double>&aa,const std::vector<double>&ss,bool layout){
  std::vector<uint64_t>key;key.reserve(6+p.size()*6+aa.size()+ss.size());key.insert(key.end(),{1,uint64_t(level),uint64_t(layout),p.size(),aa.size(),ss.size()});
  for(auto&f:p){for(double x:{f.x,f.y,f.dx,f.dy,f.weight})key.push_back(bits(x));key.push_back(uint64_t(f.contour_id));}
  for(double x:aa)key.push_back(bits(x));for(double x:ss)key.push_back(bits(x));
  for(auto&e:entries_)if(e.value->key==key){++s_.hits;e.tick=++tick_;return e.value;}
  ++s_.misses;auto v=std::make_shared<Bundle>();v->key=std::move(key);SHF::BuildPackedAngleBank(p,aa,ss,v->bank,&v->W);++s_.builds;
  if(layout){SHF::BuildPackedChunkLayouts(v->bank,v->W,v->layouts);++s_.layout_builds;}
  size_t required=v->Bytes();
  if(!cap_||required+cap_*sizeof(Entry)>limit_){++s_.fallbacks;return v;}
  if(entries_.capacity()<cap_)entries_.reserve(cap_);
  while(entries_.size()>=cap_||Bytes()+required>limit_){
   auto victim=entries_.end();for(auto i=entries_.begin();i!=entries_.end();++i)if(i->value.use_count()==1&&(victim==entries_.end()||i->tick<victim->tick))victim=i;
   if(victim==entries_.end()){++s_.fallbacks;Update();return v;}
   entries_.erase(victim);++s_.evictions;
  }
  entries_.push_back({v,++tick_});Update();return v;
 }
};
} } // namespace SHF
