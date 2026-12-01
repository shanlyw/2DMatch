#pragma once
#include "region.hpp"
#include "geometry.hpp"
#include <map>
#include <chrono>
namespace G241 {
using Feature=G238::Feature;
inline std::vector<int> Key(const SHF::PackedFeature&p,int i,int n,int w,int h){
 std::vector<int>k{NativeRow::bin(p.dx,p.dy)};
 for(int x=1;x<w-1;x+=2){int q=NativeRow::sample(x,p.x,i<n/8*8);k.push_back(q>=1&&q<w-1?q:-1);}
 for(int y=1;y<h-1;y+=2){int q=NativeRow::sample(y,p.y,i<n/8*8);k.push_back(q>=1&&q<h-1?q:-1);}return k;
}
struct Delta {std::vector<Feature>remove,add;};
struct Owner {
 int w,h,n,nx,ny,ns;std::vector<std::vector<G238::ScorePlan>>plans;std::vector<std::vector<Delta>>deltas;size_t terms=0,dense_terms=0,bytes=0;
 Owner(const G235::Input&in):w(in.labels.cols),h(in.labels.rows),n(in.n),nx(in.nx),ny(in.ny),ns(in.ns){
  if(n<0||n>8191||ns<1)throw std::runtime_error("unsupported count");auto field=NativeStream::field(in.labels);
  for(auto&angle:in.bank){plans.emplace_back();deltas.emplace_back(ns);std::map<std::vector<int>,std::vector<Feature>>prev;
   for(int s=0;s<ns;++s){if(int(angle[s].size())!=n)throw std::runtime_error("point count changed");plans.back().emplace_back(field,angle[s]);auto&plan=plans.back().back();bytes+=plan.Payload();std::map<std::vector<int>,std::vector<Feature>>curr;
    for(int i=0;i<n;++i)curr[Key(angle[s][i],i,n,w,h)].push_back(plan.points[i]);
    if(!s)terms+=n;else{auto&d=deltas.back()[s];for(auto&[key,v]:prev){size_t shared=curr.count(key)?std::min(v.size(),curr.at(key).size()):0;for(size_t i=shared;i<v.size();++i)d.remove.push_back(v[i]);}for(auto&[key,v]:curr){size_t shared=prev.count(key)?std::min(v.size(),prev.at(key).size()):0;for(size_t i=shared;i<v.size();++i)d.add.push_back(v[i]);}terms+=d.remove.size()+d.add.size();for(auto*list:{&d.remove,&d.add}){bytes+=list->capacity()*sizeof(Feature);for(auto&p:*list)bytes+=(p.xt.capacity()+p.yt.capacity())*sizeof(int);}}
    dense_terms+=n;prev=std::move(curr);
   }
  }
 }
 void Apply(const NativeStream::Field&field,const std::vector<Feature>&points,std::vector<short>&sum,bool subtract)const{
  const __m128i lut=_mm_setr_epi8(4,4,1,0,0,0,-1,-4,-4,-4,-1,0,0,0,1,4),mask=_mm_set1_epi8(15),invalid=_mm_set1_epi8(-1);
  for(int gy=0;gy<ny;++gy){short*dst=sum.data()+gy*nx;for(auto&p:points){int y=p.fast_y?1+2*gy+p.yoff:p.yt[gy];if(y<1||y>=h-1||p.lo>=p.hi)continue;int gx=p.lo;
   if(p.regular){auto*src=field.phase[p.first&1].data()+y*field.pitch+p.first/2;auto direction=_mm_set1_epi8(char(p.d));
    for(;gx+16<=p.hi;gx+=16){auto b=_mm_loadu_si128((const __m128i*)(src+gx-p.lo));auto v=_mm_andnot_si128(_mm_cmpeq_epi8(b,invalid),_mm_shuffle_epi8(lut,_mm_and_si128(_mm_sub_epi8(b,direction),mask)));auto a=_mm256_cvtepi8_epi16(v),old=_mm256_loadu_si256((const __m256i*)(dst+gx));_mm256_storeu_si256((__m256i*)(dst+gx),subtract?_mm256_sub_epi16(old,a):_mm256_add_epi16(old,a));}
    for(;gx<p.hi;++gx){int b=src[gx-p.lo];if(b!=255)dst[gx]+=short((subtract?-1:1)*NativeRow::lut[(b-p.d)&15]);}
   }else for(;gx<p.hi;++gx){int x=p.xt[gx];if(!x)continue;int b=field.phase[x&1][y*field.pitch+x/2];if(b!=255)dst[gx]+=short((subtract?-1:1)*NativeRow::lut[(b-p.d)&15]);}
  }}
 }
 struct Result{uint64_t hash=0;size_t peaks=0,cells=0;};
 Result Run(const cv::Mat&labels,bool delta)const{
  if(labels.cols!=w||labels.rows!=h||labels.type()!=CV_8UC1)throw std::runtime_error("changed dimensions/type");auto field=NativeStream::field(labels);std::vector<Result>jobs(plans.size()*ns);shm2d_detail::integer_peak::Table table(n);
  auto collect=[&](size_t job,const std::vector<short>&sum){auto pk=shm2d_detail::compact_response::peaks(sum,nx,ny,n,table);auto&r=jobs[job];r.cells=sum.size();r.peaks=pk.size();for(auto i:pk){G235::Add(r.hash,i);G235::Add(r.hash,uint16_t(sum[i]));}};
  if(delta){
   #pragma omp parallel for schedule(dynamic,1) num_threads(4)
   for(int a=0;a<int(plans.size());++a){auto sum=G238::Row(field,plans[a][0]);collect(a*ns,sum);for(int s=1;s<ns;++s){Apply(field,deltas[a][s].remove,sum,true);Apply(field,deltas[a][s].add,sum,false);collect(a*ns+s,sum);}}
  }else{
   #pragma omp parallel for schedule(dynamic,1) num_threads(4)
   for(int j=0;j<int(jobs.size());++j){auto sum=G238::Row(field,plans[j/ns][j%ns]);collect(j,sum);}
  }
  Result out;for(auto&r:jobs){out.cells+=r.cells;out.peaks+=r.peaks;G235::Add(out.hash,r.hash);}return out;
 }
 void Check(const G235::Input&in,const std::filesystem::path&captured,size_t&cells,size_t&peaks)const{
  auto field=NativeStream::field(in.labels);shm2d_detail::integer_peak::Table table(n);
  for(int a=0;a<int(plans.size());++a){auto sum=G238::Row(field,plans[a][0]);std::vector<short>saved;if(!captured.empty())saved=G235::Read<short>(captured/("scores_"+std::to_string(a)+".bin"));
   for(int s=0;s<ns;++s){if(s){Apply(field,deltas[a][s].remove,sum,true);Apply(field,deltas[a][s].add,sum,false);}auto dense=G238::Row(field,plans[a][s]);auto original=NativeStream::row(field,in.bank[a][s]);if(sum.size()!=dense.size()||sum.size()!=original.size())throw std::runtime_error("size mismatch");for(size_t i=0;i<sum.size();++i){if(sum[i]!=dense[i]||sum[i]!=original[i]||(!saved.empty()&&sum[i]!=saved[s*sum.size()+i]))throw std::runtime_error("response mismatch");}cells+=sum.size();auto p=shm2d_detail::compact_response::peaks(sum,nx,ny,n,table),q=shm2d_detail::compact_response::peaks(dense,nx,ny,n,table);if(p!=q)throw std::runtime_error("peak mismatch");peaks+=p.size();}
  }
 }
};
}
