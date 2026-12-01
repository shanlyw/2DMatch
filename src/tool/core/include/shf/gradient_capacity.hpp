#pragma once
#include <opencv2/core.hpp>
#include <array>
#include <stdexcept>
#include <limits>
namespace SHF {
// Research only. One sequential owner; no global allocator or shared-frame cache.
class GradientCapacityPool {
  struct Slot {cv::Mat mat;bool used=false;};
  std::array<std::array<Slot,5>,32> slots_{};
  bool active_=false;
  size_t limit_,bytes_=0,peak_=0;
  static size_t Bytes(const cv::Mat&m){return m.total()*m.elemSize();}
  static void Exclusive(const cv::Mat&m){if(m.u && m.u->refcount!=1)throw std::runtime_error("pool_live_alias");}
public:
  size_t allocations=0,reuses=0,fallbacks=0;
  explicit GradientCapacityPool(size_t limit=size_t(512)*1024*1024):limit_(limit){}
  GradientCapacityPool(const GradientCapacityPool&)=delete;
  GradientCapacityPool&operator=(const GradientCapacityPool&)=delete;
  ~GradientCapacityPool()=default;
  void Begin(){if(active_)throw std::runtime_error("pool_busy");active_=true;for(auto&l:slots_)for(auto&s:l)s.used=false;}
  void Borrow(int level,int role,cv::Size size,cv::Mat&dst){
    if(!active_||!dst.empty())throw std::runtime_error("pool_borrow_contract");
    if(level<0||level>=int(slots_.size())||role<0||role>=5)throw std::runtime_error("pool_slot");
    auto&s=slots_[level][role];if(s.used)throw std::runtime_error("pool_duplicate_lease");Exclusive(s.mat);s.used=true;
    const size_t need=size_t(size.width)*size_t(size.height)*sizeof(float),old=Bytes(s.mat);
    if(s.mat.size()!=size||s.mat.type()!=CV_32F){
      s.mat.release();bytes_-=old;
      if(need>limit_-bytes_){++fallbacks;return;}
      s.mat.create(size,CV_32F);bytes_+=Bytes(s.mat);peak_=std::max(peak_,bytes_);++allocations;
    }else ++reuses;
    dst=s.mat;
  }
  void End(){if(!active_)throw std::runtime_error("pool_not_active");for(auto&l:slots_)for(auto&s:l){Exclusive(s.mat);if(!s.used){bytes_-=Bytes(s.mat);s.mat.release();}}active_=false;}
  void Close(){if(active_)throw std::runtime_error("pool_close_active");for(auto&l:slots_)for(auto&s:l){Exclusive(s.mat);s.mat.release();s.used=false;}bytes_=0;}
  void Poison(){if(active_)throw std::runtime_error("pool_poison_active");for(auto&l:slots_)for(auto&s:l){Exclusive(s.mat);if(!s.mat.empty())s.mat.setTo(std::numeric_limits<float>::quiet_NaN());}}
  size_t bytes()const{return bytes_;}size_t peak()const{return peak_;}size_t limit()const{return limit_;}
};
}
