#include <exception>
#include <omp.h>

static bool g268_sparse=false;
static EdgeBoundary scene_model_edges(const cv::Mat&im){cv::Mat gray,blurred,edge,gx,gy;cv::cvtColor(im,gray,cv::COLOR_BGR2GRAY);cv::GaussianBlur(gray,blurred,{5,5},1.5);cv::Canny(blurred,edge,40,120,3,true);cv::Sobel(gray,gx,CV_32F,1,0,3);cv::Sobel(gray,gy,CV_32F,0,1,3);EdgeBoundary b;b.limit_rows=im.rows;b.limit_cols=im.cols;b.rows.resize(im.rows);for(int y=1;y<im.rows-1;++y)for(int x=1;x<im.cols-1;++x)if(edge.at<uchar>(y,x)){double u=gx.at<float>(y,x),v=gy.at<float>(y,x),m=std::sqrt(u*u+v*v);if(m>=1)b.rows[y].push_back({x,u/m,v/m,double(x),double(y)});}return b;}


static EdgeBoundary scene_model_edges_reused(const cv::Mat&im,const cv::Mat&gray,bool sparse=g268_sparse,
                                            bool parallel_index=false){
 if(!sparse)return scene_model_edges(im);
 CV_Assert(gray.type()==CV_8UC1&&gray.size()==im.size());
 cv::Mat blurred,edge;cv::GaussianBlur(gray,blurred,{5,5},1.5);cv::Canny(blurred,edge,40,120,3,true);
 EdgeBoundary b;b.limit_rows=im.rows;b.limit_cols=im.cols;b.rows.resize(im.rows);
 const auto make_row=[&](int y){const auto*p=gray.ptr<uchar>(y-1);const auto*q=gray.ptr<uchar>(y);const auto*r=gray.ptr<uchar>(y+1);const auto*e=edge.ptr<uchar>(y);
 for(int x=1;x<im.cols-1;++x)if(e[x]){
 double u=(int(p[x+1])-p[x-1])+2*(int(q[x+1])-q[x-1])+(int(r[x+1])-r[x-1]);
 double v=(int(r[x-1])-p[x-1])+2*(int(r[x])-p[x])+(int(r[x+1])-p[x+1]);
 double m=std::sqrt(u*u+v*v);if(m>=1)b.rows[y].push_back({x,u/m,v/m,double(x),double(y)});
 }};
 const int team=std::min(4,omp_get_max_threads());
 if(parallel_index && team>1 && gray.total()>=1000000){
  std::vector<std::exception_ptr> errors(im.rows);
  #pragma omp parallel for num_threads(team) schedule(static, 16)
  for(int y=1;y<im.rows-1;++y){try{make_row(y);}catch(...){errors[y]=std::current_exception();}}
  for(const auto& error:errors) if(error) std::rethrow_exception(error);
 }else for(int y=1;y<im.rows-1;++y) make_row(y);
 return b;
}


