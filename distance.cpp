// Point-to-polyline distances and their analytic gradient.
// Each observation may impose an upper bound (+1), a lower bound (-1)
// or an equality (0) on its distance from the moving pen center.
#include <algorithm>
#include <cmath>
#include <vector>
extern "C" double evaluate(const double* p, int n, const double* obs, int m,
                           double r, double* grad, double* radius_grad) {
    std::vector<double> u(n),v(n),inv(n);
    for(int k=0;k<n-1;k++) {
        u[k]=p[2*k+2]-p[2*k]; v[k]=p[2*k+3]-p[2*k+1];
        inv[k]=1.0/(u[k]*u[k]+v[k]*v[k]+1.e-14);
    }
    double energy=0;
    for(int i=0;i<m;i++,obs+=4) {
        double best=1.e20, bx=0,by=0,bt=0;
        int index=0;
        for(int k=0;k<n-1;k++) {
            const double dx=obs[0]-p[2*k],dy=obs[1]-p[2*k+1];
            double t=std::clamp((dx*u[k]+dy*v[k])*inv[k],0.,1.);
            double x=t*u[k]-dx, y=t*v[k]-dy;
            double sq=x*x+y*y;
            if(sq<best) {
                best=sq; bx=x; by=y; bt=t; index=k;
            }
        }
        const double dist=std::sqrt(best+1.e-12);
        const double delta=dist-r;
        if(obs[2]*delta<0) continue;
        // Smooth robust penalty on large violations, to bound the influence
        // of a spurious pixel, without dropping missing branches entirely.
        const double s=std::sqrt(1+delta*delta/4.);
        energy+=obs[3]*8*(s-1.);
        const double h=obs[3]*2*delta/s;
        *radius_grad-=h;
        const double d=h/dist;
        grad[2*index]+=(1-bt)*d*bx;
        grad[2*index+1]+=(1-bt)*d*by;
        grad[2*index+2]+=bt*d*bx;
        grad[2*index+3]+=bt*d*by;
    }
    return energy;
}
