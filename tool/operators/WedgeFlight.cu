// Force-free, straight flights in unfolded space are an independent
// reference for a reflecting wedge. Test the actual device walk, including
// continuation across a batch of hops. No drift, packing or wall contacts.
#include <cuda_runtime.h>
#include "GpuPrecisionTypes.H"
#include "Diagnostics.H"
#include "ParticleTrackingFace.H"
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <cmath>
#include <iostream>

#define GPU_OPERATOR_THERMAL 0
#define GPU_OPERATOR_TIME double
#include "GpuOperatorContract.cuh"
using ParticleFaceKinds=ugkp::particleTracking::GasFaceKinds;
using R=GpuReal;
namespace ugkp { struct PackingReception { enum {insideDonor=-4,denied=-2}; }; }
struct Bounds {__device__ bool contains(double,double,double) const {return false;}};
struct DeviceState {
    int particleCapacity=1,nCells=1,pCellId[1]{},pStatus[1]{1},cellPlaneCount[1]{2},
        cellPlaneStart[1]{},cellFaceKind[2]{1,1},cellFaceId[2]{0,1},
        cellFaceNeighbor[2]{-1,-1},maxFaceWalkHops=12;
    ugkp::diagnostics::DeviceContext* diagnostics=nullptr;
    double px[1]{},py[1]{},pz[1]{},planeNx[2]{},planeNy[2]{},planeNz[2]{},
        planeD[2]{},cellLength[1]{.003},Cx[1]{},Cy[1]{},Cz[1]{},
        facePeriodicDx[2]{},facePeriodicDy[2]{},facePeriodicDz[2]{};
    R pux[1]{},puy[1]{},puz[1]{},puxOld[1]{},puyOld[1]{},puzOld[1]{},cellFaceRestitution[2]{1,1};
    struct {int* next=nullptr; Bounds* donorBounds=nullptr;} reception;
};
struct Shift {R x,y,z;};
__device__ Shift particleFlightShift(DeviceState&,int) {return {};}
__device__ R flightVelocitySum(R a,R b,R v) {return (a+b)+v;}
__device__ bool tryPackingTransit(DeviceState&,int,int,int) {asm("trap;");return false;}
__device__ void recordPackingBedHit(DeviceState&,int,int,double) {asm("trap;");}
__device__ bool isPeriodicFace(DeviceState&,int) {return false;}
__device__ double clampMin(double a,double b) {return fmax(a,b);}
__device__ double clampRange(double a,double b,double c) {return fmax(b,fmin(a,c));}
#include "operators/pointInsideCell.cuh"
#include "GpuParticleTransport.cuh"

struct Vec {double x,y,z;};
__device__ Vec operator*(double t,Vec a) {return {t*a.x,t*a.y,t*a.z};}
__device__ Vec operator+(Vec a,Vec b) {return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ double dot(Vec a,Vec b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ double uniform(unsigned a) {
    a=1664525u*a+1013904223u;
    a^=a>>16;a*=2246822519u;a^=a>>13;
    return (a+.5)/4294967296.;
}
struct Error {double radial,speed,axial,moment,outside;int valid,batches;};
__global__ void flight(Error* error,ugkp::diagnostics::DeviceContext* diagnostic,int n) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    constexpr double pi=3.141592653589793,dt=3.e-7;
    const double halfAngle=pi*(i%3==0?2:i%3==1?5:12)/360;
    const double phase=i%7?2*pi*uniform(4*i):0;
    const Vec axis={cos(phase),sin(phase),0},r={-sin(phase),cos(phase),0},z={0,0,1};
    const double angle=halfAngle*(2*uniform(4*i+1)-1);
    const Vec dir=cos(angle)*r+sin(angle)*z,tangent=(-sin(angle))*r+cos(angle)*z;
    const double radius=pow(10.,-7.+2.7*uniform(4*i+2));
    const double swirl=(i/3)%3==0?0:((i/3)%3==1?.1:120)*(2*uniform(4*i+3)-1);
    const Vec initial=radius*dir,v=1500.*axis+(-100.)*dir+swirl*tangent;
    DeviceState s;
    s.diagnostics=diagnostic;
    for(int j=0;j<2;++j) {
        const Vec normal=(-sin(halfAngle))*r+((j?1:-1)*cos(halfAngle))*z;
        s.planeNx[j]=normal.x;s.planeNy[j]=normal.y;s.planeNz[j]=normal.z;
    }
    s.Cx[0]=.002*r.x;s.Cy[0]=.002*r.y;
    s.px[0]=initial.x;s.py[0]=initial.y;s.pz[0]=initial.z;
    s.pux[0]=s.puxOld[0]=R(v.x);s.puy[0]=s.puyOld[0]=R(v.y);s.puz[0]=s.puzOld[0]=R(v.z);
    const Vec u={s.pux[0],s.puy[0],s.puz[0]},freeEnd=initial+dt*u;
    const int cell=trackOneParticleLocalFaceWalk<>(s,0,dt);
    const Vec end={s.px[0],s.py[0],s.pz[0]},w={s.pux[0],s.puy[0],s.puz[0]};
    const double x0=dot(initial,r),x=dot(end,r),xf=dot(freeEnd,r);
    const double angleChange=fabs(atan2(x0*freeEnd.z-initial.z*xf,x0*xf+initial.z*freeEnd.z));
    error[i]={fabs(hypot(x,end.z)-hypot(xf,freeEnd.z)),fabs(sqrt(dot(w,w))-sqrt(dot(u,u))),
        fabs(dot(w,axis)-dot(u,axis)),fabs(fabs(x*w.z-end.z*dot(w,r))-fabs(x0*u.z-initial.z*dot(u,r))),
        fabs(end.z)*cos(halfAngle)-x*sin(halfAngle),cell==0 && s.pStatus[0]==1 && s.pCellId[0]==0,
        angleChange>(s.maxFaceWalkHops+1)*2*halfAngle};
}
static void check(cudaError_t e) {
    if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));
}
int main() {
    constexpr int n=300001;
    using D=ugkp::diagnostics::DeviceContext;
    D* diagnostic=nullptr;D status{};
    Error* dev=nullptr;std::vector<Error> host(n);
    check(cudaMalloc(&diagnostic,sizeof(D)));check(cudaMemset(diagnostic,0,sizeof(D)));
    check(cudaMalloc(&dev,n*sizeof(Error)));
    flight<<<(n+127)/128,128>>>(dev,diagnostic,n);check(cudaGetLastError());
    check(cudaMemcpy(host.data(),dev,n*sizeof(Error),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(&status,diagnostic,sizeof(D),cudaMemcpyDeviceToHost));
    check(cudaFree(dev));check(cudaFree(diagnostic));
    Error max{};int failed=0,batches=0;
    constexpr double dv=128*GPU_REAL_EPSILON*1600;
    for(const auto& e:host) {
        batches+=e.batches;
        failed+=!(e.valid && e.radial<4.e-9 && e.speed<dv && e.axial<dv
            && e.moment<1.e-7+dv*1.e-4 && e.outside<=3.01e-12);
        max.radial=std::max(max.radial,e.radial);max.speed=std::max(max.speed,e.speed);
        max.axial=std::max(max.axial,e.axial);max.moment=std::max(max.moment,e.moment);
        max.outside=std::max(max.outside,e.outside);
    }
    std::cout<<"flight fp="<<8*sizeof(R)<<" cases="<<n<<" failed="<<failed
        <<" site="<<status.firstFatal.sourceSiteId<<" long="<<batches
        <<" dr="<<max.radial<<" dv="<<max.speed<<" axial="<<max.axial
        <<" angular="<<max.moment<<" outside="<<max.outside<<std::endl;
    return failed || status.fatalClaim || !batches;
}
