// IRLS/Gauss-Newton for the fixed-endpoint swept path in recover.energy.
// Compile with g++ -std=c++17 -O3 -fPIC -shared optimize.cpp -o optimize.so
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace {
constexpr int band = 4;   // second differences couple coordinates i and i+4
constexpr int chunk = 8;  // conservative rejection of small runs of segments

struct Row {
    double a[band+1]{};    // lower triangle, a[d] = H[i, i-d]
    double rhs{}, border{};
};

struct Normal {
    std::vector<Row> h;
    double rr = 0, rhs = 0;

    explicit Normal(int count) : h(count) {}

    // A linearized scalar residual with contiguous coordinates.
    void add(int i, const double j[4], double weight, double residual, bool width) {
        double g = weight * residual;
        for (int k = 0; k < 4; ++k) {
            Row& row = h[i+k];
            row.rhs -= g*j[k];
            double wj = weight*j[k];
            for (int t = 0; t <= k; ++t) row.a[k-t] += wj*j[t];
            if (width) row.border -= wj;
        }
        if (width) {
            rr += weight;
            rhs += g;
        }
    }

    // Endpoints occupy the first and last two rows, excluded from the solve.
    // Forward solve both right sides and eliminate the radius via the
    // Schur complement, then back-substitute for the path update.
    double solve(double damping, double* step, bool width) {
        const int end = int(h.size())-2;
        double r_rhs = rhs;
        double schur = rr + damping;
        for (int i=2; i<end; ++i) {
            Row& row = h[i];
            row.a[0] += damping;
            const int span = std::min(band, i-2);
            for (int d=span; d>=1; --d) {
                const Row& prev = h[i-d];
                double v = row.a[d];
                for (int k=d+1; k<=span; ++k) v -= row.a[k]*prev.a[k-d];
                v *= prev.a[0];
                row.a[d] = v;
                row.a[0] -= v*v;
                row.rhs -= v*prev.rhs;
                row.border -= v*prev.border;
            }
            row.a[0] = 1./std::sqrt(row.a[0]);
            row.rhs *= row.a[0];
            row.border *= row.a[0];
            schur -= row.border*row.border;
            r_rhs -= row.border*row.rhs;
        }
        const double dr = width ? r_rhs/schur : 0.;
        for (int i=end-1; i>=2; --i) {
            double v = h[i].rhs - dr*h[i].border;
            for (int d=1; d<=band && i+d<end; ++d) v -= h[i+d].a[d]*step[i+d];
            step[i] = v*h[i].a[0];
        }
        return dr;
    }
};

struct Segment { double x,y,dx,dy,inv; };
struct Box { double l,r,b,t; };

struct Nearest {
    double sq=1.e20,x=0,y=0,t=0;
    int index=0;

    void visit(const Segment& seg, int k, const double* o) {
        double rx=o[0]-seg.x, ry=o[1]-seg.y;
        double u=std::clamp((rx*seg.dx+ry*seg.dy)*seg.inv,0.,1.);
        double ax=u*seg.dx-rx, ay=u*seg.dy-ry;
        double dist2=ax*ax+ay*ay;
        if (dist2<sq || (dist2==sq && k<index)) {
            sq=dist2; x=ax; y=ay; t=u; index=k;
        }
    }
};

struct Problem {
    int n,m;
    const double *obs, *dir;
    double target;
    bool width;
    std::vector<Segment> segments;
    std::vector<Box> boxes;
    std::vector<int> hint;

    Problem(int n_, int m_, const double* o, const double* d, double s, bool w)
        : n(n_),m(m_),obs(o),dir(d),target(s),width(w),
          segments(n-1),boxes((n-2)/chunk+1),hint(m,-1) {}

    double build(const double* p, double r, Normal& sys) {
        double value=0.;
        if (width) {
            value=.8*(r-2.6)*(r-2.6);
            sys.rr=1.6;
            sys.rhs=-1.6*(r-2.6);
        }
        for (int i=0; i<n-1; ++i) {
            int j=2*i;
            double dx=p[j+2]-p[j], dy=p[j+3]-p[j+1];
            double sq=dx*dx+dy*dy;
            segments[i]={p[j],p[j+1],dx,dy,1./(sq+1.e-14)};
            double d=std::max(std::sqrt(sq),1.e-8);
            value+=.46*(d-target)*(d-target)+.07*d;
            double jac[]={-dx/d,-dy/d,dx/d,dy/d};
            sys.add(j,jac,.92,d-target+.07/.92,false);
        }
        for (int i=0; i<n; ++i) {
            double x=(i==n-1?dir[2]:segments[i].dx)-(i?segments[i-1].dx:dir[0]);
            double y=(i==n-1?dir[3]:segments[i].dy)-(i?segments[i-1].dy:dir[1]);
            double scale=std::sqrt(1.+(x*x+y*y)/1.5);
            value+=.84*(scale-1.);
            double w=.56/scale;
            for (int j=2*i; j<=2*i+1; ++j) {
                double g=w*((j&1)?y:x);
                // Only free rows are used. The middle coefficient at
                // boundary knots never enters the reduced system.
                sys.h[j].rhs+=2*g;
                sys.h[j].a[0]+=4*w;
                if (i>0) {
                    sys.h[j-2].rhs-=g;
                    sys.h[j-2].a[0]+=w;
                    sys.h[j].a[2]-=2*w;
                }
                if (i+1<n) {
                    sys.h[j+2].rhs-=g;
                    sys.h[j+2].a[0]+=w;
                    sys.h[j+2].a[2]-=2*w;
                    if (i>0) sys.h[j+2].a[4]+=w;
                }
            }
        }

        for (int i=0; i<n-1; i+=chunk) {
            Box box{p[2*i],p[2*i],p[2*i+1],p[2*i+1]};
            for (int k=i+1; k<=std::min(n-1,i+chunk); ++k) {
                box.l=std::min(box.l,p[2*k]); box.r=std::max(box.r,p[2*k]);
                box.b=std::min(box.b,p[2*k+1]); box.t=std::max(box.t,p[2*k+1]);
            }
            boxes[i/chunk]=box;
        }

        const double* o=obs;
        int last=0;
        for (int i=0; i<m; ++i,o+=4) {
            if (!width && o[2]<0.) continue;
            Nearest best;
            // The previous segment is an upper bound only. Recheck all
            // boxes that might contain an equally close or closer segment.
            int start=hint[i]<0?last:hint[i];
            best.visit(segments[start],start,o);
            // One segment inside the pen already certifies an upper bound.
            if (o[2]>0 && best.sq+1.e-12<r*r) continue;
            double limit=o[2]<0 ? r*r : 1.e20;
            for (int j=0; j<n-1; j+=chunk) {
                const Box& b=boxes[j/chunk];
                double dx=std::max(0.,std::max(b.l-o[0],o[0]-b.r));
                double dy=std::max(0.,std::max(b.b-o[1],o[1]-b.t));
                if (dx*dx+dy*dy>std::min(limit,best.sq)+1.e-12) continue;
                if (j+chunk<n) {
                    for (int k=j; k<j+chunk; ++k)
                        best.visit(segments[k],k,o);
                } else {
                    for (int k=j; k<n-1; ++k) best.visit(segments[k],k,o);
                }
            }
            hint[i]=last=best.index;
            double d=std::sqrt(best.sq+1.e-12), delta=d-r;
            if (o[2]*delta<0.) continue;
            double s=std::sqrt(1.+delta*delta/4.);
            value+=8.*o[3]*(s-1.);
            double a=(1.-best.t)/d, b=best.t/d;
            double jac[]={a*best.x,a*best.y,b*best.x,b*best.y};
            sys.add(2*best.index,jac,2.*o[3]/s,delta,width);
        }
        return value;
    }
};
}  // namespace

extern "C" double optimize(double* p, int n, const double* obs, int m, double* radius,
                           const double* direction, double step, int width, int iterations) {
    if (n<2 || m<0 || !p || (m && !obs) || !radius || !direction)
        return std::numeric_limits<double>::quiet_NaN();
    Problem problem(n,m,obs,direction,step,width!=0);
    Normal sys(2*n);
    double r=width?*radius:0.;
    double value=problem.build(p,r,sys);
    double damping=.025;
    std::vector<double> update(2*n),trial(p,p+2*n);
    for (int it=0; it<iterations; ++it) {
        double dr=sys.solve(damping,update.data(),width!=0);
        double norm2=dr*dr;
        for (int i=2;i<2*n-2;++i) norm2+=update[i]*update[i];
        if (!(norm2>1.e-14)) break;
        double alpha=dr<0. ? std::min(1.,-.95*r/dr) : 1.;
        bool accepted=false;
        for (int back=0;back<6;++back,alpha*=.5) {
            for (int i=2;i<2*n-2;++i) trial[i]=p[i]+alpha*update[i];
            double next_r=r+alpha*dr;
            std::fill(sys.h.begin(),sys.h.end(),Row{});
            double next=problem.build(trial.data(),next_r,sys);
            if (next<=value) {
                std::copy(trial.begin()+2,trial.end()-2,p+2);
                value=next; r=next_r;
                damping=back?damping*3.:std::max(.001,damping*.5);
                accepted=true;
                break;
            }
        }
        if (!accepted) break;
    }
    *radius=r;
    return value;
}
