#pragma once
#include "compact_axis.hpp"
#include <fstream>
#include <filesystem>
#include <array>
#include <numeric>
namespace G235 {
namespace fs=std::filesystem;
struct Input {cv::Mat labels;int nx=0,ny=0,ns=0,n=0;std::vector<std::vector<std::vector<SHF::PackedFeature>>> bank;};
template<class T>std::vector<T> Read(const fs::path&p){std::ifstream f(p,std::ios::binary|std::ios::ate);if(!f)throw std::runtime_error("missing input");size_t bytes=size_t(f.tellg());if(bytes%sizeof(T))throw std::runtime_error("input size");std::vector<T>v(bytes/sizeof(T));f.seekg(0);f.read((char*)v.data(),bytes);return v;}
inline Input Load(const fs::path&dir){Input in;int w,h,na;std::ifstream meta(dir/"meta.tsv");std::string line;std::getline(meta,line);meta>>w>>h>>in.nx>>in.ny>>na>>in.ns>>in.n;auto raw=Read<unsigned char>(dir/"labels.bin");if(raw.size()!=size_t(w*h))throw std::runtime_error("labels size");in.labels=cv::Mat(h,w,CV_8U,raw.data()).clone();
 for(int slot=0;fs::exists(dir/("points_"+std::to_string(slot)+".bin"));++slot){auto p=Read<float>(dir/("points_"+std::to_string(slot)+".bin"));auto bins=Read<int>(dir/("bins_"+std::to_string(slot)+".bin"));if(p.size()!=size_t(in.ns*in.n*4)||bins.size()!=size_t(in.ns*in.n))throw std::runtime_error("bank size");std::vector<std::vector<SHF::PackedFeature>>a(in.ns);for(int s=0;s<in.ns;++s)for(int i=0;i<in.n;++i){size_t j=(s*in.n+i)*4;SHF::PackedFeature f;f.x=p[j];f.y=p[j+1];f.dx=p[j+2];f.dy=p[j+3];if(NativeRow::bin(f.dx,f.dy)!=bins[s*in.n+i])throw std::runtime_error("bin mismatch");a[s].push_back(f);}in.bank.push_back(std::move(a));}return in;}
struct Axis {int a,b,k;bool empty,outside;};
inline Axis Box(int a,int b,int extent){Axis v;v.empty=b<1||a>=extent-1;v.outside=a<1||b>=extent-1;a=std::max(1,std::min(extent-2,a));b=std::max(1,std::min(extent-2,b));v.a=a;int len=b-a+1;v.k=0;while((1<<(v.k+1))<=len)++v.k;v.b=b-(1<<v.k)+1;return v;}
struct Point {int d;std::vector<Axis>x,y;};
struct Plan {int angle,s0,s1;std::vector<Point>p;};
struct Maps {
 int w,h,kx,ky;size_t bytes=0;std::vector<cv::Mat>tables;
 Maps(int width,int height):w(width),h(height){kx=ky=1;while((1<<kx)<=w)++kx;while((1<<ky)<=h)++ky;tables.resize(16*kx*ky);}
 int Id(int d,int x,int y)const{return (d*ky+y)*kx+x;}
 bool Build(const cv::Mat&labels,const std::vector<Plan>&plans,size_t limit){
  std::vector<char>needed(tables.size());for(auto&plan:plans)for(auto&p:plan.p)for(auto&y:p.y)for(auto&x:p.x)if(!x.empty&&!y.empty)needed[Id(p.d,x.k,y.k)]=1;
  size_t count=std::count(needed.begin(),needed.end(),char(1));if(count>limit/size_t(w*h))return false;
  bytes=count*size_t(w*h);
  #pragma omp parallel for schedule(static) num_threads(4)
  for(int d=0;d<16;++d){cv::Mat values(h,w,CV_8U);for(int y=0;y<h;++y)for(int x=0;x<w;++x){int b=labels.at<unsigned char>(y,x);values.at<unsigned char>(y,x)=uchar(4+(b==255?0:NativeRow::lut[(b-d)&15]));}
   for(int y=0;y<ky;++y)for(int x=0;x<kx;++x){int id=Id(d,x,y);if(!needed[id])continue;cv::dilate(values,tables[id],cv::getStructuringElement(cv::MORPH_RECT,cv::Size(1<<x,1<<y)),cv::Point(0,0),1,cv::BORDER_CONSTANT,cv::Scalar(0));}
  }return true;
 }
 int Query(int d,const Axis&x,const Axis&y)const{if(x.empty||y.empty)return 0;const auto&t=tables[Id(d,x.k,y.k)];const uchar*a=t.ptr<uchar>(y.a),*b=t.ptr<uchar>(y.b);int v=std::max(std::max(a[x.a],a[x.b]),std::max(b[x.a],b[x.b]))-4;return x.outside||y.outside?std::max(0,v):v;}
};
inline std::vector<Plan> Plans(const Input&in,size_t&payload){std::vector<Plan>out;int bx=(in.nx+3)/4,by=(in.ny+3)/4,body=in.n/8*8;for(int a=0;a<int(in.bank.size());++a)for(int s=0;s<in.ns;s+=3){Plan plan;plan.angle=a;plan.s0=s;plan.s1=std::min(s+3,in.ns);for(int i=0;i<in.n;++i){Point p;p.d=NativeRow::bin(in.bank[a][s][i].dx,in.bank[a][s][i].dy);for(int ss=s;ss<plan.s1;++ss)if(NativeRow::bin(in.bank[a][ss][i].dx,in.bank[a][ss][i].dy)!=p.d)throw std::runtime_error("scale bin mismatch");
  for(int axis=0;axis<2;++axis){int count=axis?by:bx,extent=axis?in.labels.rows:in.labels.cols,nanchors=axis?in.ny:in.nx;auto&v=axis?p.y:p.x;v.reserve(count);for(int block=0;block<count;++block){int low=INT_MAX,high=INT_MIN;int first=1+2*(block*4),last=1+2*std::min(block*4+3,nanchors-1);for(int ss=s;ss<plan.s1;++ss){auto&f=in.bank[a][ss][i];float delta=axis?f.y:f.x;low=std::min(low,NativeRow::sample(first,delta,i<body));high=std::max(high,NativeRow::sample(last,delta,i<body));}v.push_back(Box(low,high,extent));}payload+=v.capacity()*sizeof(Axis);}
  plan.p.push_back(std::move(p));}out.push_back(std::move(plan));}return out;}
struct Stats {size_t bytes=0,plan_bytes=0,queries=0,skipped=0,cells=0,peaks=0;bool fallback=false;uint64_t hash=0;};
inline void Add(uint64_t&h,uint64_t v){h=(h^v)*1099511628211ull;}
inline Stats Bound(const Input&in,std::vector<cv::Mat>*saved=nullptr,size_t limit=size_t(32)*1024*1024){Stats st;{
 auto field=NativeStream::field(in.labels); // common source field creation counted in both arms
 auto plans=Plans(in,st.plan_bytes);Maps maps(in.labels.cols,in.labels.rows);if(!maps.Build(in.labels,plans,limit)){st.fallback=true;return st;}st.bytes=maps.bytes;
 int bx=(in.nx+3)/4,by=(in.ny+3)/4;std::vector<Stats>jobs(plans.size());std::vector<cv::Mat>masks(saved?plans.size():0);
 shm2d_detail::integer_peak::Table threshold(in.n);int minimum=threshold.Valid()?threshold.minimum:1;
 #pragma omp parallel for schedule(dynamic,1) num_threads(4)
 for(int pi=0;pi<int(plans.size());++pi){auto&plan=plans[pi];auto&s=jobs[pi];cv::Mat keep(in.ny,in.nx,CV_8U,cv::Scalar(0));for(int y=0;y<by;++y)for(int x=0;x<bx;++x){int upper=0;bool rejected=false;for(int i=0;i<in.n;++i){auto&p=plan.p[i];upper+=maps.Query(p.d,p.x[x],p.y[y]);++s.queries;if(upper+4*(in.n-i-1)<minimum){rejected=true;break;}}if(in.n==0)rejected=true;if(!rejected)keep(cv::Rect(x*4,y*4,std::min(4,in.nx-x*4),std::min(4,in.ny-y*4))).setTo(1);}
  cv::Mat needed;cv::dilate(keep,needed,cv::Mat::ones(3,3,CV_8U),cv::Point(1,1),1,cv::BORDER_CONSTANT,cv::Scalar(0));s.cells=size_t(in.nx)*in.ny*(plan.s1-plan.s0);s.skipped=(size_t(in.nx)*in.ny-cv::countNonZero(needed))*(plan.s1-plan.s0);for(int y=0;y<needed.rows;++y)for(int x=0;x<needed.cols;++x)Add(s.hash,needed.at<uchar>(y,x));if(saved)masks[pi]=std::move(needed);
 }
 for(auto&s:jobs){st.queries+=s.queries;st.skipped+=s.skipped;st.cells+=s.cells;Add(st.hash,s.hash);}if(saved)*saved=std::move(masks);
 }return st;}
inline Stats Original(const Input&in){Stats st;{auto field=NativeStream::field(in.labels);shm2d_detail::integer_peak::Table threshold(in.n);std::vector<Stats>jobs(in.bank.size()*in.ns);
 #pragma omp parallel for schedule(dynamic,1) num_threads(4)
 for(int k=0;k<int(jobs.size());++k){int a=k/in.ns,s=k%in.ns;auto response=shm2d_detail::compact_response::row_compact_coordinates(field,in.bank[a][s]);auto peaks=shm2d_detail::compact_response::peaks(response,in.nx,in.ny,in.n,threshold);jobs[k].peaks=peaks.size();for(int idx:peaks){Add(jobs[k].hash,idx);Add(jobs[k].hash,uint16_t(response[idx]));}}
 for(auto&s:jobs){st.peaks+=s.peaks;Add(st.hash,s.hash);}st.cells=size_t(in.bank.size())*in.ns*in.nx*in.ny;
 }return st;}
inline Stats Validate(const Input&in,const fs::path&dir){std::vector<cv::Mat>masks;auto stats=Bound(in,&masks);if(stats.fallback)throw std::runtime_error("unexpected quality fallback");auto field=NativeStream::field(in.labels);shm2d_detail::integer_peak::Table threshold(in.n);size_t checked=0;for(int a=0;a<int(in.bank.size());++a)for(int s=0;s<in.ns;++s){int pi=a*((in.ns+2)/3)+s/3;auto response=shm2d_detail::compact_response::row_compact_coordinates(field,in.bank[a][s]);auto ref=Read<short>(dir/("scores_"+std::to_string(a)+".bin"));if(ref.size()!=size_t(in.ns*in.nx*in.ny))throw std::runtime_error("reference dimensions");if(!std::equal(response.begin(),response.end(),ref.begin()+size_t(s)*in.nx*in.ny))throw std::runtime_error("original reference mismatch");auto sparse=response;for(int y=0;y<in.ny;++y)for(int x=0;x<in.nx;++x)if(!masks[pi].at<uchar>(y,x)){int idx=y*in.nx+x;if(in.n&&response[idx]>=threshold.minimum)throw std::runtime_error("unsafe mask");sparse[idx]=short(-4*in.n);}auto before=shm2d_detail::compact_response::peaks(response,in.nx,in.ny,in.n,threshold),after=shm2d_detail::compact_response::peaks(sparse,in.nx,in.ny,in.n,threshold);if(before!=after)throw std::runtime_error("peak identity/order mismatch");for(int idx:after)if(sparse[idx]!=response[idx])throw std::runtime_error("peak score mismatch");stats.peaks+=before.size();checked+=response.size();}if(checked!=stats.cells)throw std::runtime_error("work mismatch");auto capped=Bound(in,nullptr,1);if(in.n&& !capped.fallback)throw std::runtime_error("budget gate failure");return stats;}
}
