#include "gpu/WallDistanceSearch.cuh"
#include "thermal/AttachedParticleGeometry.H"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>

using namespace ugkp::gpu::geometry;
namespace referenceWall {
__global__ void exhaustive(int n,TopologyView t,const Point* p,const Point* x,int count,
    const int* walls,WallDistanceResult* out){
    const int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=n)return;
    double best=count?maximumDistance:0.;
    int bad=-1;
    for(int i=0;i<count;++i){
        const int f=walls[i],b=t.faceOffsets[f];
        for(int j=b+1;j+1<t.faceOffsets[f+1];++j){
            const double z=extended::triangleDistance(x[q],p[t.facePoints[b]],p[t.facePoints[j]],p[t.facePoints[j+1]]);
            if(!std::isfinite(z)){if(bad<0)bad=f;}
            else if(z<best)best=z;
        }
    }
    out[q]={best,bad};
}

template<class T> void upload(Array<T>& d,const std::vector<T>& x,cudaStream_t stream){
    d.reserve(x.size());
    if(!x.empty())checked(cudaMemcpyAsync(d.pointer,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice,stream));
}

long long check(int count,int width,int n,double scale,double origin,bool anomalies){
    std::mt19937 rng(336721+count);
    std::uniform_real_distribution<double> random(-1.,1.);
    std::vector<int> offsets{0},indices,walls(count);
    std::iota(walls.begin(),walls.end(),0);
    std::shuffle(walls.begin(),walls.end(),rng);
    std::vector<Point> p,x;
    for(int f=0;f<count;++f){
        const Point v{random(rng),random(rng),random(rng)};
        for(int k=0;k<3+f%5;++k){
            const double u=double(k)*6.283185307179586/(3+f%5);
            Point a=v+Point{.1*std::cos(u),.1*std::sin(u),.01*random(rng)};
            if(f%29==1)a=v;
            if(f%37==2)a.y=v.y+1.e-14*k;
            if(f%41==3)a={.125*k,0.,.125*k};
            if(f%43==4)a.z=0.;
            indices.push_back(int(p.size()));p.push_back(a);
        }
        offsets.push_back(int(p.size()));
    }
    for(int i=0;i<n;++i){
        Point q{random(rng),random(rng),random(rng)};
        if(!p.empty()&&i%5==0)q=p[i%p.size()];
        if(!p.empty()&&i%7==2)q=p[i%p.size()]+Point{1.e-11,0.,-1.e-12};
        if(i%11==4)q={.125*i,0.,.125*i};
        if(i%13==6)q={1.e5,-1.e6,1.e-3};
        x.push_back(q);
    }
    const auto convert=[&](Point a){return a*scale+Point{origin,-origin,.125*origin};};
    for(auto& q:p)q=convert(q);
    for(auto& q:x)q=convert(q);
    if(anomalies){
        p.at(offsets.at(walls.at(7))).x=std::numeric_limits<double>::quiet_NaN();
        p.at(offsets.at(walls.at(21))+1).z=std::numeric_limits<double>::infinity();
        x[0].x=std::numeric_limits<double>::infinity();
    }
    auto& plan=ugkp::gpu::workPlan();
    plan.faceBlockThreads=width;plan.cellBlockThreads=width;plan.reductionBlockThreads=width;
    Array<int> dOffsets,dIndices,dWalls,changed;
    Array<Point> points,centres;
    Array<WallDistanceResult> actual,previous,reference;
    cudaStream_t stream;
    checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    upload(dOffsets,offsets,stream);upload(dIndices,indices,stream);upload(dWalls,walls,stream);
    upload(points,p,stream);upload(centres,x,stream);
    actual.reserve(n);previous.reserve(n);reference.reserve(n);changed.reserve(1);
    const TopologyView t{dOffsets.pointer,dIndices.pointer,nullptr,nullptr,nullptr,nullptr,nullptr};
    const CoincidentWallDistance reuse{changed.pointer,previous.pointer};
    WallSearchStorage storage;storage.reserve(count);
    checked(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    checked(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    prepareWallBounds(count,t,points.pointer,dWalls.pointer,storage,stream,changed.pointer);
    evaluateWallDistances(n,t,points.pointer,centres.pointer,count,dWalls.pointer,storage.tree.pointer,actual.pointer,stream,reuse);
    checked(cudaStreamEndCapture(stream,&graph));
    checked(cudaGraphInstantiateWithFlags(&exec,graph,0));
    std::vector<WallDistanceResult> observed(n),expected(n);
    for(int replay=0;replay<4;++replay){
        const int move=replay%2==0;
        if(replay==2){
            for(auto& a:p){a.x+=scale*.01;a.y-=(a.z*1.e-3);a.z*=.998;}
            upload(points,p,stream);
        }
        checked(cudaMemcpyAsync(changed.pointer,&move,sizeof(int),cudaMemcpyHostToDevice,stream));
        checked(cudaGraphLaunch(exec,stream));
        if(move){
            exhaustive<<<(n+63)/64,64,0,stream>>>(n,t,points.pointer,centres.pointer,count,dWalls.pointer,reference.pointer);
            checked(cudaGetLastError());
            checked(cudaMemcpyAsync(previous.pointer,reference.pointer,n*sizeof(WallDistanceResult),cudaMemcpyDeviceToDevice,stream));
            checked(cudaMemcpyAsync(expected.data(),reference.pointer,n*sizeof(WallDistanceResult),cudaMemcpyDeviceToHost,stream));
        }
        checked(cudaMemcpyAsync(observed.data(),actual.pointer,n*sizeof(WallDistanceResult),cudaMemcpyDeviceToHost,stream));
        checked(cudaStreamSynchronize(stream));
        for(int q=0;q<n;++q){
            const auto a=observed[q],b=expected[q];
            if(a.invalidFace!=b.invalidFace||std::memcmp(&a.distance,&b.distance,sizeof(double))){
                std::cerr.precision(17);
                std::cerr<<"wall mismatch "<<count<<" "<<width<<" "<<replay<<" "<<q<<" "
                    <<a.distance<<" "<<b.distance<<" "<<a.invalidFace<<" "<<b.invalidFace<<'\n';
                throw std::runtime_error("wall distance differs from full triangle scan");
            }
        }
    }
    checked(cudaGraphExecDestroy(exec));checked(cudaGraphDestroy(graph));checked(cudaStreamDestroy(stream));
    return 4LL*n;
}
}

int main(){
    using referenceWall::check;
    using ugkp::thermal::attachedGeometry::closestTriangle;
    const auto p=closestTriangle({.25,.375,2.},{0,0,0},{1,0,0},{0,1,0});
    const auto q=closestTriangle({1.,1.,0},{0,0,0},{1,0,0},{0,1,0});
    if(!p.valid||p.b!=.25||p.c!=.375||!q.valid||q.b!=.5||q.c!=.5)return 1;
    long long total=0;
    for(int n:{0,1,2,7,31,32,33,127,129,1025})
        total+=check(n,n==0?1:n==1025?128:1+(n*17)%128,n<=7?2049:129,1.,0.,false);
    for(auto scale:{1.e-149,1.e-40,1.e-20,1.e-6,1.,1.e18,1.e40,1.e145})
        total+=check(41,64,79,scale,0.,false);
    total+=check(259,128,103,1.,1.e9,false);
    total+=check(257,96,67,1.,0.,true);
    std::cout<<"Wall distance and invalid face checks "<<total<<" passed\n";
}
