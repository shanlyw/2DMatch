#pragma once
// ZR164 mode-4 direction confirmation, unchanged score/acceptance gates.
namespace demo_direction {
inline void check(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
static bool inside_angle(double a,double lo,double hi){
 if(!std::isfinite(a)||!std::isfinite(lo)||!std::isfinite(hi)||hi<lo)return false;
 if(hi-lo>=360)return true;
 double d=std::fmod(a-lo,360.);if(d<0)d+=360.;return d<=hi-lo+1e-9;
}
static void angle_tests(){
 check(inside_angle(-180,-180,180)&&inside_angle(180,-180,180),"full");
 check(inside_angle(-175,170,190)&&inside_angle(175,170,190)&&!inside_angle(0,170,190),"cross180");
 check(inside_angle(-5,350,370)&&inside_angle(5,350,370)&&!inside_angle(20,350,370),"crosszero");
 check(inside_angle(360,0,0)&&!inside_angle(.1,0,0),"zero");
 check(!inside_angle(0,10,-10)&&inside_angle(-90,-100,-80)&&!inside_angle(-70,-100,-80),"invalid/narrow");
 check(inside_angle(190,170,190)&&!inside_angle(190.01,170,190),"endpoint");
}
struct Entry {int idx=0;Pred original{},proposed{};double base=0,best=0,final_score=0,spare=0;std::string reason;};
struct Stats{double prep=0,score=0;long long calls=0,final_calls=0,spare_calls=0;int changed=0,unconfirmed=0,auto_candidates=0,auto_probes=0,auto_skipped=0,auto_triggered=0,auto_local_rejected=0;std::vector<Entry> entries;};
static Stats confirm(std::vector<Pred>&v,SceneContext&scene,const ModelPyramid&model,const std::vector<FeaturePoint>&spare,const std::vector<double>&families,double gate,double lo,double hi,int mode,bool local_trigger=false){
 if(local_trigger)check(mode==4&&families.size()<=4,"JR07 bounded local trigger requires mode4 and <=4 families");
 Stats st;if(v.empty())return st;auto t=Clock::now();check(EnsureLevelGradient(scene,0,false)==Status::Ok,"gradient");st.prep=ms_between(t,Clock::now());t=Clock::now();
 auto&sl=scene.layers[0];auto&feats=model.layers[0].verify_features;PoseScoreOptions opt;opt.exact_early_reject=false;opt.greediness_enabled=false;
 for(size_t i=0;i<v.size();++i){if(i>=64){++st.unconfirmed;continue;}auto original=v[i];Pose p;p.row=original.row;p.col=original.col;p.angle_deg=original.ang;p.scale=original.scale;
 auto base=ScorePose(feats,sl.gx,sl.gy,p,opt);++st.calls;double best=base.score;Pose winner=p;
 // Auto uses only this frame's original shape score, never GT or file names.
 if(mode==4){
  ++st.auto_candidates;bool trigger=false;
  for(size_t f=1;f<families.size();++f){
   if(!local_trigger){
    auto q=p;q.angle_deg=std::remainder(q.angle_deg+families[f],360.);
    if(!inside_angle(q.angle_deg,lo,hi))continue;
    auto probe=ScorePose(feats,sl.gx,sl.gy,q,opt);++st.calls;++st.auto_probes;
    if(probe.complete&&probe.score>base.score+1e-9)trigger=true;
   }else{
    // At most 3 alternative families x27 probes, stop on first trigger.
    // This is a heuristic opportunity test, not a safe rejection bound.
    for(int da:{-2,0,2}){for(int dy=-1;dy<=1;++dy){for(int dx=-1;dx<=1;++dx){
     auto q=p;q.row+=dy;q.col+=dx;q.angle_deg=std::remainder(q.angle_deg+families[f]+da,360.);
     if(!inside_angle(q.angle_deg,lo,hi))continue;
     auto probe=ScorePose(feats,sl.gx,sl.gy,q,opt);++st.calls;++st.auto_probes;
     if(probe.complete&&probe.score>base.score+1e-9){trigger=true;break;}
    }if(trigger)break;}if(trigger)break;}
    if(trigger)break;
   }
  }
  if(!trigger){++st.auto_skipped;Entry e;e.idx=int(i);e.original=original;e.proposed=original;
   e.base=e.best=base.score;e.final_score=original.score;e.spare=-1;e.reason="auto_probe_skip";
   st.entries.push_back(e);continue;}
  ++st.auto_triggered;
 }

 for(double offset:families)for(int da:{-2,0,2})for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){auto q=p;q.row+=dy;q.col+=dx;q.angle_deg=std::remainder(q.angle_deg+offset+da,360.);auto s=ScorePose(feats,sl.gx,sl.gy,q,opt);++st.calls;if(s.score>best+1e-9){best=s.score;winner=q;}}
 Entry e;e.idx=int(i);e.original=original;e.proposed=original;e.base=base.score;e.best=best;e.final_score=original.score;e.spare=-1;e.reason="unchanged";
 // Auto repairs a different direction; local score polishing remains off.
 if(mode==4&&best>base.score+1e-9&&std::abs(std::remainder(winner.angle_deg-p.angle_deg,360.))<=15.){
  ++st.auto_local_rejected;e.reason="auto_local_reject";st.entries.push_back(e);continue;
 }

 if(best>base.score+1e-9&&best>=gate){
  Pred candidate{float(winner.row),float(winner.col),float(winner.angle_deg),float(best),original.scale};e.proposed=candidate;e.final_score=best;bool pass=true;
  if(mode==3||mode==4){
   Pose q;q.row=candidate.row;q.col=candidate.col;q.angle_deg=candidate.ang;q.scale=candidate.scale;
   auto final=ScorePose(feats,sl.gx,sl.gy,q,opt);++st.final_calls;e.final_score=final.score;candidate.score=float(final.score);e.proposed=candidate;
   if(!inside_angle(q.angle_deg,lo,hi)){pass=false;e.reason="angle_reject";}
   else if(!final.complete||final.score<gate||double(candidate.score)<gate){pass=false;e.reason="verify_reject";}
   else {e.spare=spare.empty()?1.:ScorePose(spare,sl.gx,sl.gy,q,opt).score;if(!spare.empty())++st.spare_calls;if(e.spare<.5){pass=false;e.reason="spare_reject";}}
  }
  if(pass){v[i]=candidate;++st.changed;e.reason="accepted";}
 }
 st.entries.push_back(e);
 }shm2d_detail::Deduplicate(v);st.score=ms_between(t,Clock::now());return st;
}

}

namespace demo_direction {
// Template-only, integer edge-lattice self-similarity (ZR157 recipe).
inline std::vector<double> families(const std::vector<FeaturePoint>&pool){
 if(pool.empty())return {0};
 double bx=pool[0].x,by=pool[0].y;for(auto&p:pool){bx=std::min(bx,p.x);by=std::min(by,p.y);}
 std::map<std::pair<int,int>,size_t> grid;
 for(size_t i=0;i<pool.size();++i){auto&p=pool[i];int x=int(std::nearbyint(p.x-bx)),y=int(std::nearbyint(p.y-by));
  check(std::abs(p.x-bx-x)<1e-7&&std::abs(p.y-by-y)<1e-7,"non-lattice direction pool");
  check(grid.emplace(std::make_pair(x,y),i).second,"duplicate direction pool");}
 std::vector<double> scores(180);
 for(int ai=0;ai<180;++ai){double a=ai*2*3.14159265358979323846/180,c=std::cos(a),s=std::sin(a),sum=0,weight=0;
  for(auto&p:pool){double x=c*p.x-s*p.y,y=s*p.x+c*p.y,nx=c*p.dx-s*p.dy,ny=s*p.dx+c*p.dy;
   int ix=int(std::nearbyint(x-bx)),iy=int(std::nearbyint(y-by));double bestd=std::numeric_limits<double>::infinity(),dot=0;bool found=false;
   for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){auto it=grid.find({ix+dx,iy+dy});if(it==grid.end())continue;auto&q=pool[it->second];double d=(x-q.x)*(x-q.x)+(y-q.y)*(y-q.y),v=std::max(-1.,std::min(1.,nx*q.dx+ny*q.dy));
    if(d<=1+1e-9){if(d<bestd-1e-12||(std::abs(d-bestd)<=1e-12&&v>dot)){bestd=d;dot=v;}found=true;}}
   if(found)sum+=dot*p.weight;weight+=p.weight;}
  scores[ai]=weight>0?sum/weight:0;}
 auto dist=[](double a,double b){return std::abs(std::remainder(a-b,360.));};std::vector<int> peaks;
 for(int i=0;i<180;++i)if(dist(i*2,0)>15&&scores[i]>=scores[(i+179)%180]&&scores[i]>=scores[(i+1)%180])peaks.push_back(i);
 std::sort(peaks.begin(),peaks.end(),[&](int a,int b){return scores[a]!=scores[b]?scores[a]>scores[b]:a<b;});
 std::vector<double> out{0};for(int i:peaks){bool ok=true;for(double b:out)if(dist(i*2,b)<=15)ok=false;if(ok)out.push_back(i*2.);if(out.size()==4)break;}return out;
}
}
