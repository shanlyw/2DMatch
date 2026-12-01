#pragma once
// Included after g110_source.hpp by parallel_source.hpp. The frozen source is
// intentionally a single-include implementation unit, not an ordinary header.
namespace shm2d_detail { namespace integer_peak {
inline bool First(int s,int n){return !(double(s)/(4.*n)<.45);}
inline bool Relative(int s,int b,int n){return !(double(s)/(4.*n)+1e-15<double(b)/(4.*n)*.95);}
struct Table {
 int n=0,maximum=0,minimum=0;std::vector<int> threshold;
 explicit Table(int count):n(count){if(n<1||n>8191)return;maximum=4*n;while(minimum<=maximum&&!First(minimum,n))++minimum;threshold.resize(maximum+1);int s=0;for(int b=0;b<=maximum;++b){while(s<=maximum&&!Relative(s,b,n))++s;threshold[b]=s;}}
 bool Valid()const{return !threshold.empty();}
 bool Accept(int s,int b)const{return s>=minimum&&s>=threshold[b];}
};
inline std::vector<int> peaks(const std::vector<int>&scores,int nx,int ny,int n,const Table&t,bool*did_fallback=nullptr){
 if(did_fallback)*did_fallback=false;
 if(!t.Valid()||n!=t.n){if(did_fallback)*did_fallback=true;return NativeRow::peaks(scores,nx,ny,n);}
 std::vector<int>out;for(int y=0;y<ny;++y)for(int x=0;x<nx;++x){int s=scores[y*nx+x];if(s<t.minimum)continue;int best=s;for(int yy=std::max(0,y-1);yy<=std::min(ny-1,y+1);++yy)for(int xx=std::max(0,x-1);xx<=std::min(nx-1,x+1);++xx)best=std::max(best,scores[yy*nx+xx]);if(best>t.maximum){if(did_fallback)*did_fallback=true;return NativeRow::peaks(scores,nx,ny,n);}if(s<t.threshold[best])continue;out.push_back(y*nx+x);}return out;
}
}

} // namespace shm2d_detail
