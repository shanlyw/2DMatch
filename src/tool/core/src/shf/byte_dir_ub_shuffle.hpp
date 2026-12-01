// Private implementation, included inside namespace SHF after the original row kernel.
// Fixed Q12 outward bounds and exact double fallback retained from g29-g33.
#if SHF_BYTE_SHUFFLE_COMPILED
struct ShuffleQuant {bool valid=false;std::vector<std::array<int16_t,17>> lut;};
static double ShuffleUp(double v){return std::nextafter(v,INFINITY);}
static ShuffleQuant BuildShuffleQuant(const ByteDirUbAccel&a,double W){
 ShuffleQuant q;if(a.n<=0||a.n>4096||!(W>0)||!std::isfinite(W))return q;
 q.lut.resize(a.n);
 for(int j=0;j<a.n;++j){double w=a.w[j];q.lut[j].fill(0);if(!(w>0))continue;
   if(!std::isfinite(w)||w>W)return q;
   for(int b=0;b<17;++b){double cos=b==16?1.:double(a.cos[j][b]);
     if(!std::isfinite(cos)||cos< -1||cos>1)return q;
     // Binary32*binary32 is exact in binary64. Division is rounded upward
     // by one nextafter; scaling by 2^12 is exact for finite normal values.
     double v=std::ceil(ShuffleUp((w*cos)/W)*4096.);
     if(!std::isfinite(v)||v< -4096||v>4097)return q;
     q.lut[j][b]=int16_t(v);
   }
 }
 q.valid=true;return q;
}
struct alignas(16) ShuffleBytes {std::array<uint8_t,16> lo{},hi{};};
struct ByteDirUbShuffle {double W=0;ShuffleQuant q;std::vector<ShuffleBytes> bytes;};
static ByteDirUbShuffle BuildShuffleTable(const ByteDirUbAccel&a,double W){ByteDirUbShuffle t;t.W=W;t.q=BuildShuffleQuant(a,W);if(!t.q.valid)return t;
 t.bytes.resize(a.n);for(int j=0;j<a.n;++j)for(int b=0;b<16;++b){uint16_t v=uint16_t(t.q.lut[j][b]);t.bytes[j].lo[b]=uint8_t(v);t.bytes[j].hi[b]=uint8_t(v>>8);}return t;}
static std::pair<int,int> ShuffleSpan(int x0,int ox,int count,int step,int cols){
 long long first=static_cast<long long>(x0)+ox;
 long long left=first<1?(1-first+step-1)/step:0;
 long long right=first>cols-2?0:(static_cast<long long>(cols)-2-first)/step+1;
 int r=int(std::clamp(right,0LL,static_cast<long long>(count)));
 return {int(std::clamp(left,0LL,static_cast<long long>(r))),r};
}
template<bool vectorized>static bool RejectRowShuffle(const ByteDirUbAccel&a,const ByteDirUbShuffle&t,double W,const cv::Mat&m,
 int y,int x0,int count,int step,double gate,double eps,PolarityMode pol,uint8_t*out,std::vector<int32_t>*capture=nullptr){
 if(capture)capture->clear();
 auto fallback=[&](){RejectRowFeatureMajor(a,W,m,y,x0,count,step,gate,eps,out);return false;};
 if(!out||count<=0||!t.q.valid||pol!=PolarityMode::UsePolarity||!(W>0)||m.empty()||m.type()!=CV_8U||step<1)return fallback();
 double radius=std::max(AnchorRadius(m,x0,y),AnchorRadius(m,double(x0)+double(count-1)*step,y));
 double T=(gate-(eps>0?eps:1e-9))*W-a.roundoff_slack,absweight=0;
 thread_local std::vector<int> active,pending;
 thread_local std::vector<int32_t> sum;
 thread_local std::vector<double> exact;
 active.clear();pending.clear();sum.resize(count);std::fill(sum.begin(),sum.end(),0);
 for(int j=0;j<a.n;++j){double w=a.w[j];if(!(w>0))continue;
   if(!(radius<a.sampling_safe_radius[j]))T-=w;
   else if(y+a.oy[j]>=1&&y+a.oy[j]<m.rows-1){active.push_back(j);absweight=ShuffleUp(absweight+w);}
 }
 if(!std::isfinite(T)||!std::isfinite(absweight))return fallback();
 double ne=8.*(active.size()+2)*std::numeric_limits<double>::epsilon();
 double error=ShuffleUp((ne/(1-ne))*absweight);
 double lower=std::nextafter(T-error,-INFINITY);lower=std::nextafter(lower/W,-INFINITY)*4096.;
 if(!std::isfinite(lower)||lower<=double(INT32_MIN)||lower>=double(INT32_MAX))return fallback();
 int32_t cutoff=int32_t(std::ceil(lower));
 for(int j:active){const auto*row=m.ptr<uint8_t>(y+a.oy[j]);const auto*lut=t.q.lut[j].data();
   auto span=ShuffleSpan(x0,a.ox[j],count,step,m.cols);int i=span.first;
   if constexpr(vectorized){if(step==1||step==2){
     __m128i low=_mm_load_si128(reinterpret_cast<const __m128i*>(t.bytes[j].lo.data()));
     __m128i high=_mm_load_si128(reinterpret_cast<const __m128i*>(t.bytes[j].hi.data()));
     __m128i even=_mm_setr_epi8(0,2,4,6,8,10,12,14,-1,-1,-1,-1,-1,-1,-1,-1);
     __m128i zero=_mm_setzero_si128(),upper=_mm_set1_epi8(char(0xf0));
     __m128i wlo=_mm_set1_epi8(char(uint16_t(lut[16])&255)),whi=_mm_set1_epi8(char(uint16_t(lut[16])>>8));
     for(;i+16<=span.second;i+=16){int x=int(static_cast<long long>(x0)+static_cast<long long>(i)*step+a.ox[j]);
       __m128i bins=_mm_loadu_si128(reinterpret_cast<const __m128i*>(row+x));
       if(step==2){__m128i b1=_mm_loadu_si128(reinterpret_cast<const __m128i*>(row+x+16));
         bins=_mm_unpacklo_epi64(_mm_shuffle_epi8(bins,even),_mm_shuffle_epi8(b1,even));}
       __m128i valid=_mm_cmpeq_epi8(_mm_and_si128(bins,upper),zero);
       __m128i uncertain=_mm_cmpeq_epi8(bins,_mm_set1_epi8(char(254)));
       __m128i lo=_mm_or_si128(_mm_and_si128(_mm_shuffle_epi8(low,bins),valid),_mm_and_si128(uncertain,wlo));
       __m128i hi=_mm_or_si128(_mm_and_si128(_mm_shuffle_epi8(high,bins),valid),_mm_and_si128(uncertain,whi));
       __m128i v0=_mm_unpacklo_epi8(lo,hi),v1=_mm_unpackhi_epi8(lo,hi);
       __m128i values[4]={_mm_cvtepi16_epi32(v0),_mm_cvtepi16_epi32(_mm_srli_si128(v0,8)),_mm_cvtepi16_epi32(v1),_mm_cvtepi16_epi32(_mm_srli_si128(v1,8))};
       for(int k=0;k<4;++k){auto*dst=reinterpret_cast<__m128i*>(sum.data()+i+4*k);_mm_storeu_si128(dst,_mm_add_epi32(_mm_loadu_si128(dst),values[k]));}
     }
   }}
   for(;i<span.second;++i){int x=int(static_cast<long long>(x0)+static_cast<long long>(i)*step+a.ox[j]);auto b=row[x];if(b<16)sum[i]+=lut[b];else if(b==254)sum[i]+=lut[16];}
 }
 if(capture)*capture=sum;
 for(int i=0;i<count;++i){out[i]=sum[i]<cutoff;if(!out[i])pending.push_back(i);}
 exact.resize(pending.size());std::fill(exact.begin(),exact.end(),0.);
 for(int j:active){const auto*row=m.ptr<uint8_t>(y+a.oy[j]);double w=a.w[j];
   for(size_t k=0;k<pending.size();++k){int x=x0+pending[k]*step+a.ox[j];if(x<1||x>=m.cols-1)continue;auto b=row[x];
     if(b==254)exact[k]+=w;else if(b<16)exact[k]+=w*double(a.cos[j][b]);}
 }
 for(size_t k=0;k<pending.size();++k)out[pending[k]]=exact[k]<T;return true;
}
#endif

bool PrepareByteDirUbShuffle(ByteDirUbAccel& a,double W) {
 a.shuffle.reset();
#if SHF_BYTE_SHUFFLE_COMPILED
 if(!SimdScoreAvailable())return false;
 auto t=BuildShuffleTable(a,W);if(!t.q.valid)return false;
 a.shuffle=std::make_shared<const ByteDirUbShuffle>(std::move(t));return true;
#else
 (void)W;return false;
#endif
}
