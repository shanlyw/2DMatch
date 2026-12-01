struct IcpCorr4 { cv::Vec4d j; double r,d2; };
struct ScaleFitInterval { double lower, upper; bool valid; };
static ScaleFitInterval scale_fit_interval(double seed, double half_window, double lo, double hi) {
  const double lower = std::max(lo, seed - half_window);
  const double upper = std::min(hi, seed + half_window);
  return {lower, upper, std::isfinite(seed) && std::isfinite(half_window) &&
          std::isfinite(lo) && std::isfinite(hi) && lo > 0 && lo <= hi &&
          half_window >= 0 && lower <= upper};
}
static Pose refine_similarity(const EdgeBoundary& tpl, const EdgeBoundary& scn, Pose seed, double trim,
                       bool robust, IcpAudit* audit=nullptr, double half_window=gScaleFitHalfWindow,
                       double scale_min=gScaleFitMin, double scale_max=gScaleFitMax) {
  Pose p = seed;
  const auto limits = scale_fit_interval(seed.scale, half_window, scale_min, scale_max);
  if (!limits.valid) {
    if (audit) audit->status = "scale_bounds_fallback";
    return seed;
  }
  for (int iter = 0; iter < 15; ++iter) {
    if(audit){audit->iterations=iter+1;audit->total=int(tpl.points.size());}
    double c, s;
    RotCw(p.angle_deg, c, s);
    std::vector<IcpCorr4> pairs;
    const auto corr_t0 = Clock::now();
    for (const auto& f : tpl.points) {
      double rx = p.scale * (c * f.x - s * f.y), ry = p.scale * (s * f.x + c * f.y);
      double x = p.col + rx, y = p.row + ry, nx = c * f.dx - s * f.dy, ny = s * f.dx + c * f.dy;
      int ix = int(std::lround(x)), iy = int(std::lround(y));
      double best = 37;
      IcpCorr4 corr{};
      bool found = false;
      if(!scn.rows.empty()){
        const int er = scn.limit_rows > 0 ? scn.limit_rows : scn.edge.rows;
        if (audit && audit->touch) {
          audit->q_x0 = std::min(audit->q_x0, ix - kIcpQueryRadius);
          audit->q_x1 = std::max(audit->q_x1, ix + kIcpQueryRadius);
          audit->q_y0 = std::min(audit->q_y0, iy - kIcpQueryRadius);
          audit->q_y1 = std::max(audit->q_y1, iy + kIcpQueryRadius);
        }
        int window_n = 0;
        // Same row-major candidate order and strict tie comparison as the dense loop.
        for(int yy=std::max(1,iy-kIcpQueryRadius);yy<=std::min(er-2,iy+kIcpQueryRadius);++yy){
          const auto& row=scn.rows[yy];
          auto it=icp_row_start(scn,yy,ix-kIcpQueryRadius);
          for(;it!=row.end()&&it->x<=ix+kIcpQueryRadius;++it){
            if(audit){
              ++audit->visited;
              if (audit->touch && yy < int(audit->touch->size())) {
                auto& marks = (*audit->touch)[size_t(yy)];
                const size_t k = size_t(it - row.begin());
                if (k < marks.size()) marks[k] = 1;
              }
            }
            ++window_n;
            double gx=it->gx,gy=it->gy,ex=it->ex,ey=it->ey;
            const double dot = gx * nx + gy * ny;
            if (dot < 0.7) {
              if (audit && audit->count_gates) ++audit->dot_reject;
              continue;
            }
            double d2=(x-ex)*(x-ex)+(y-ey)*(y-ey);
            if (audit && audit->count_gates) {
              ++audit->dot_pass;
              if (d2 >= 37.0) ++audit->d2_never;
              if (found && d2 == best) ++audit->d2_tie;
              if (d2 < best) ++audit->d2_improve;
            }
            if(d2<best){best=d2;found=true;corr={{gx,gy,-gx*ry+gy*rx,gx*rx+gy*ry},gx*(x-ex)+gy*(y-ey),d2};}
          }
        }
        if (audit && audit->count_gates) {
          ++audit->queries;
          audit->max_window = std::max(audit->max_window, window_n);
          if (window_n == 0) ++audit->win0;
          else if (window_n <= 4) ++audit->win4;
          else if (window_n <= 16) ++audit->win16;
          else if (window_n <= 64) ++audit->win64;
          else ++audit->win_more;
        }
      }else{
      for (int dy = -kIcpQueryRadius; dy <= kIcpQueryRadius; ++dy)
        for (int dx = -kIcpQueryRadius; dx <= kIcpQueryRadius; ++dx) {
          int xx = ix + dx, yy = iy + dy;
          if (xx < 1 || yy < 1 || xx >= scn.edge.cols - 1 || yy >= scn.edge.rows - 1 ||
              !scn.edge.at<uchar>(yy, xx))
            continue;
          if (audit) ++audit->visited;
          double gx = scn.gx.at<float>(yy, xx), gy = scn.gy.at<float>(yy, xx), m = std::hypot(gx, gy);
          if (m == 0) continue;
          gx /= m;
          gy /= m;
          if (gx * nx + gy * ny < 0.7) continue;
          double ex = xx + scn.shift.at<float>(yy, xx) * gx, ey = yy + scn.shift.at<float>(yy, xx) * gy;
          double d2 = (x - ex) * (x - ex) + (y - ey) * (y - ey);
          if (d2 < best) {
            best = d2;
            found = true;
            corr = {{gx, gy, -gx * ry + gy * rx,gx*rx+gy*ry}, gx * (x - ex) + gy * (y - ey), d2};
          }
        }
      }
      if (found) pairs.push_back(corr);
    }
    if (audit) audit->ms_corr += ms_between(corr_t0, Clock::now());
    const auto solve_t0 = Clock::now();
    if(audit)audit->pairs=int(pairs.size());
    if (pairs.size() < std::max(size_t(12), tpl.points.size() / 2)) {
      if (audit) {
        audit->status = "coverage_fallback";
        audit->ms_solve += ms_between(solve_t0, Clock::now());
      }
      return seed;
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const IcpCorr4& a, const IcpCorr4& b) { return a.d2 < b.d2; });
    size_t keep = size_t(pairs.size() * (1 - trim));
    cv::Matx44d H = cv::Matx44d::zeros();
    cv::Vec4d rhs(0, 0, 0, 0);
    for (size_t i = 0; i < keep; ++i) {
      auto a = pairs[i];
      double w = robust ? 1.0 / std::max(1.0, std::abs(a.r)) : 1.0;
      H += w * (a.j * a.j.t());
      rhs -= w * a.j * a.r;
    }
    cv::Vec4d delta;
    if (!cv::solve(H, rhs, delta, cv::DECOMP_CHOLESKY)) {
      if (audit) {
        audit->status = "solve_fallback";
        audit->ms_solve += ms_between(solve_t0, Clock::now());
      }
      return seed;
    }
    p.col += std::clamp(delta[0], -1.0, 1.0);
    p.row += std::clamp(delta[1], -1.0, 1.0);
    p.angle_deg += std::clamp(delta[2] * kRad2Deg, -1.0, 1.0);
    p.scale = std::clamp(p.scale*std::exp(std::clamp(delta[3],-.02,.02)),limits.lower,limits.upper);
    if (icp_movement_exceeds(p, seed)) {
      if (audit) {
        audit->status = "movement_fallback";
        audit->ms_solve += ms_between(solve_t0, Clock::now());
      }
      return seed;
    }
    if (audit) audit->ms_solve += ms_between(solve_t0, Clock::now());
    if (cv::norm(delta) < 1e-5) {if(audit)audit->status="converged";break;}
  }
  return p;
}
