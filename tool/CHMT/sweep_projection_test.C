// Link against the materialized CHMT PolyhedralGeometry.o.
#include "gpu/HarmonicSweepCorrection.H"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace ugkp::gpu::geometry;
static void check(cudaError_t code){
    if(code!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(code));
}
static void close(double a,double b){
    if(!(std::abs(a-b)<1e-12)){
        std::cerr<<"got "<<a<<" expected "<<b<<"\n";
        throw std::runtime_error("invalid projected volume");
    }
}
int main(){
    HarmonicSweepDefinition d;
    d.topology.faceOffsets={0};d.offsets={0};d.harmonicTolerance=1.e-13;
    // Disjoint three-face strips. Only the two internal edges can move.
    for(int b=0;b<2;++b){
        const int start=int(d.points.size());
        for(int j=0;j<4;++j){
            const double x=b?j:j*(j+1)*.5;
            const int v=start+2*j;
            for(int side=0;side<2;++side){
                d.points.push_back({x,3.*b+side,0});
                d.fixed.push_back(1);
                d.neighbours.push_back(v+1-side);
                if(j)d.neighbours.push_back(v+side-2);
                if(j<3)d.neighbours.push_back(v+side+2);
                d.offsets.push_back(int(d.neighbours.size()));
            }
            if(j>0&&j<3)d.modes.push_back({v,v+1,{0,0,1}});
            if(j==3)continue;
            for(int p:{v,v+2,v+3,v+1})d.topology.facePoints.push_back(p);
            d.topology.faceOffsets.push_back(int(d.topology.facePoints.size()));
            d.faces.push_back(3*b+j);d.scales.push_back(b?1.:j+1.);
        }
    }
    // Widths 1,2,3 with target depths 1,1,1. The least-squares fit has
    // depths .5,1.4,.9 with total volume 6. Body two is exactly attainable.
    std::vector<double> t{-1,-2,-3,-.5,-2,-1.5};
    const double expected[]={-.5,-2.8,-2.7,-.5,-2,-1.5};
    d.recessionGroups={{0,1,2},{},{5,3,4}};
    check(cudaMalloc(&d.adjustedTargets,t.size()*sizeof(double)));
    {
        HarmonicSweepCorrection solve(d);
        // Replay the graph at different amplitudes, then apply a local pulse.
        for(double scale:{1.,1.e-7,2.e-6}){
            const bool pulse=scale==2.e-6;
            if(pulse)t={-1,0,0,0,0,0};
            const double single[]={-.5,-.8,.3,0,0,0};
            std::vector<double> values=t,rhs=t;
            for(int i=0;i<6;++i){values[i]*=scale;rhs[i]=values[i]/d.scales[i];}
            check(cudaMemcpy(d.adjustedTargets,values.data(),values.size()*sizeof(double),cudaMemcpyHostToDevice));
            const auto r=solve.solve(d.points,rhs,1.e-11,1.e-13);
            if(r.status.error||!r.status.linearValid||r.correction.size()!=16)return 2;
            check(cudaMemcpy(values.data(),d.adjustedTargets,values.size()*sizeof(double),cudaMemcpyDeviceToHost));
            for(int i=0;i<6;++i){
                const int first=i/3*8+i%3*2;
                const double actual=d.scales[i]*(r.correction[first].z+r.correction[first+2].z)*.5;
                const double want=pulse?single[i]:expected[i];
                close(values[i]/scale,want);close(actual/scale,want);
            }
            for(int v:{0,1,6,7,8,9,14,15})close(r.correction[v].z,0);
            if(scale==1.){
                // A later Newton step sees a different feasible profile from
                // an earlier tangent plane. Refit the original request.
                const double previous[]={-2,-4,0,-.5,-2,-1.5};
                double nested[]={-2,-2,0,-.5,-2,-1.5,1.e-13};
                Point* points=nullptr;double* input=nullptr;
                check(cudaMalloc(&points,d.points.size()*sizeof(Point)));
                check(cudaMalloc(&input,sizeof(nested)));
                check(cudaMemcpy(points,d.points.data(),d.points.size()*sizeof(Point),cudaMemcpyHostToDevice));
                check(cudaMemcpy(input,nested,sizeof(nested),cudaMemcpyHostToDevice));
                check(cudaMemcpy(d.adjustedTargets,previous,sizeof(previous),cudaMemcpyHostToDevice));
                cudaGraph_t graph{};cudaGraphExec_t run{};
                check(cudaGraphCreate(&graph,0));
                solve.appendBorrowed(graph,nullptr,points,input,input+6,1.e-11,{});
                check(cudaGraphInstantiateWithFlags(&run,graph,0));
                check(cudaGraphLaunch(run,nullptr));check(cudaDeviceSynchronize());
                check(cudaMemcpy(values.data(),d.adjustedTargets,sizeof(previous),cudaMemcpyDeviceToHost));
                check(cudaGraphExecDestroy(run));check(cudaGraphDestroy(graph));
                check(cudaFree(input));check(cudaFree(points));
                for(int i=0;i<6;++i)close(values[i],expected[i]);
            }
        }
    }
    check(cudaFree(d.adjustedTargets));
    std::cout<<"PASS GPU constrained recession, independent volumes, fixed edges and unequal face areas\n";
}
