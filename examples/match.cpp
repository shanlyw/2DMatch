#include <shm2d/match.hpp>
#include <opencv2/opencv.hpp>
#include <iostream>
int main(int argc,char**argv){
 if(argc!=3){std::cerr<<"Usage: shm2d_match template scene\n";return 1;}
 auto tpl=cv::imread(argv[1],0),scene=cv::imread(argv[2],0);
 if(tpl.empty()||scene.empty())return 2;
 auto view=[](const cv::Mat&m){return shm2d::ImageView{m.data,m.cols,m.rows,m.step,shm2d::PixelFormat::Gray8};};
 shm2d::Model model;
 if(model.Build(view(tpl))!=shm2d::Status::Ok)return 3;
 auto r=model.Match(view(scene));
 if(r.status!=shm2d::Status::Ok)return 4;
 for(auto&p:r.detections)std::cout<<p.x<<","<<p.y<<","<<p.angle_deg<<","<<p.score<<"\n";
 return 0;
}
