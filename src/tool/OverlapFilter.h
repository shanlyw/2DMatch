#pragma once
#include "../engines/ShmfModel.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <stdexcept>
namespace demo_overlap {
inline std::vector<cv::Point2f> footprint(const cv::Mat& gray){
 cv::Mat blur,edge;cv::GaussianBlur(gray,blur,{5,5},1.5);cv::Canny(blur,edge,40,120,3,true);std::vector<cv::Point> pts;cv::findNonZero(edge,pts);if(pts.empty())throw std::runtime_error("No edge footprint");cv::Point2f p[4];cv::minAreaRect(pts).points(p);std::vector<cv::Point2f> out;for(auto v:p)out.emplace_back(v.x-gray.cols*.5f,v.y-gray.rows*.5f);return out;
}
// Final-output-only; strict intersection / smaller area, not IoU.
inline size_t apply(std::vector<DemoDetection>& ps,const std::vector<cv::Point2f>& shape,double limit,int period,double angle_limit=5){
 if(!std::isfinite(limit)||limit<0||limit>1||(period!=360&&period!=180))throw std::runtime_error("Invalid final overlap parameters");
 if(limit==1 || ps.size()<2)return 0;
 std::vector<std::vector<cv::Point2f>> polys;std::vector<double> area;
 for(auto&p:ps){double a=p.angle*3.14159265358979323846/180,c=std::cos(a),s=std::sin(a);std::vector<cv::Point2f> poly;for(auto&q:shape)poly.emplace_back(float(p.x+p.scale*(c*q.x-s*q.y)),float(p.y+p.scale*(s*q.x+c*q.y)));area.push_back(std::abs(cv::contourArea(poly)));polys.push_back(std::move(poly));}
 std::vector<size_t> order(ps.size()),kept;std::iota(order.begin(),order.end(),size_t(0));std::stable_sort(order.begin(),order.end(),[&](size_t a,size_t b){return ps[a].score>ps[b].score;});
 for(size_t i:order){bool duplicate=false;for(size_t j:kept){const auto& a=ps[i]; const auto& b=ps[j];
  if(std::abs(std::remainder(a.angle-b.angle,double(period)))>angle_limit||b.scale<=0||std::abs(a.scale/b.scale-1)>.05)continue;double minimum=std::min(area[i],area[j]);if(minimum<=0)continue;std::vector<cv::Point2f> intersection;double overlap=cv::intersectConvexConvex(polys[i],polys[j],intersection);if(overlap/minimum>limit){duplicate=true;break;}}if(!duplicate)kept.push_back(i);}
 size_t removed=ps.size()-kept.size();std::sort(kept.begin(),kept.end());size_t n=0;for(size_t i:kept)ps[n++]=ps[i];ps.resize(n);return removed;
}
}
