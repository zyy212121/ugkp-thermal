#include "PolyhedralGeometry.H"
#include "HarmonicSweepCorrection.H"
#include "WorkPlan.H"
#include "WarpReduction.cuh"
#include "ResidentStageGeometry.H"
#include "StageGeometryMath.H"
#include "ResidentSurfaceGeometry.H"
#include "ResidentSurfaceSeams.H"
#include "ResidentWallMatching.H"
#include "../gasWall/ResidentWallMatching.cuh"
#include "SurfaceGeometryMath.H"
#include "../Diagnostics.H"
#include "ExtendedGeometryMath.H"
#include "PinnedTransferQueue.cuh"
#include "DeviceValue.cuh"
#include <cuda_runtime.h>
#include <cub/device/device_merge_sort.cuh>
#include <cooperative_groups.h>
#include <algorithm>
#include <climits>
#include <limits>
#include <cstring>
#include <list>
#include <unordered_map>
#include <cstdint>
#include <stdexcept>
#include <string>
namespace ugkp { namespace gpu { namespace geometry { namespace {
void checked(cudaError_t status){if(status!=cudaSuccess)throw std::runtime_error(std::string("CUDA polyhedral geometry: ")+cudaGetErrorString(status));}
template<class Stage,class Input,class... Args>
void launchStageGraph(cudaGraphExec_t& executable,Stage& stage,Input* input,cudaStream_t stream,Args... args){
    if(!executable){
        cudaGraph_t graph=nullptr;
        checked(cudaGraphCreate(&graph,0));
        try{
            stage.appendTo(graph,nullptr,input,args...);
            checked(cudaGraphInstantiateWithFlags(&executable,graph,0));
        }catch(...){cudaGraphDestroy(graph);throw;}
        checked(cudaGraphDestroy(graph));
    }
    checked(cudaGraphLaunch(executable,stream));
}
template<class T> struct Array {
    T* pointer=nullptr;std::size_t capacity=0;
    ~Array(){if(pointer)cudaFree(pointer);}
    Array()=default;Array(const Array&)=delete;Array& operator=(const Array&)=delete;
    void reserve(std::size_t count){if(count<=capacity)return;T* next=nullptr;checked(cudaMalloc(reinterpret_cast<void**>(&next),count*sizeof(T)));
        if(pointer)cudaFree(pointer);pointer=next;capacity=count;}
    void upload(const std::vector<T>& value,PinnedTransferQueue& transfer){reserve(value.size());transfer.upload(pointer,value.data(),value.size()*sizeof(T));}
    void download(std::vector<T>& value,std::size_t count,PinnedTransferQueue& transfer){value.resize(count);transfer.download(value.data(),pointer,count*sizeof(T));}
};
__global__ void facesKernel(int count,TopologyView t,const Point* points,FaceResult* out){
    const int face=blockIdx.x*blockDim.x+threadIdx.x;if(face<count)out[face]=faceGeometry(face,t,points);}
__global__ void rebuildFacesKernel(int count,TopologyView t,const Point* points,FaceResult* out,Point* area){
    const int f=blockIdx.x*blockDim.x+threadIdx.x;if(f<count){out[f]=faceGeometry(f,t,points);area[f]=out[f].area;}}
__global__ void rebuildCellsKernel(int count,TopologyView t,const Point* points,const Point* area,CellResult* out,Point* centres){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c<count){out[c]=cellGeometry(c,t,points,area);centres[c]=out[c].centre;}}
__global__ void cellsKernel(int count,TopologyView t,const Point* points,const Point* area,CellResult* out){
    const int cell=blockIdx.x*blockDim.x+threadIdx.x;if(cell<count)out[cell]=cellGeometry(cell,t,points,area);}
__global__ void sweepKernel(int count,TopologyView t,const Point* old,const Point* endpoint,SweepResult* out){
    const int face=blockIdx.x*blockDim.x+threadIdx.x;if(face<count)out[face]=faceSweep(face,t,old,endpoint);}
__global__ void surfaceEdgesKernel(int count,TopologyView t,const Point* old,const Point* end,const SurfaceEdge* edges,
    bool empty,int segments,double scale,EdgeResult* out){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<count)out[i]=surfaceEdge(t,old,end,edges[i],empty,segments,scale);
}
template<class Input>
__global__ void boundaryMotionKernel(int count,Input input,
    const int* offsets,const int* incident,const int* sideOffsets,const int* sides,const int* patches,Point* normals,BoundaryMotionPoint* out){
    const int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=count)return;
    const BoundaryMotionDeviceInput operation=input;const Point* areas=operation.area;
    const BoundaryMotionFace* faces=operation.faces;const double dt=operation.interval;
    BoundaryMotionPoint r;Point support;
    for(int k=offsets[p];k<offsets[p+1];++k){const auto face=faces[incident[k]];const Point av=areas[face.face],normal=normalized(av);
        const double area=magnitude(av);const Point delta=normal*(face.offset-face.previousOffset)+face.supportVelocity*dt;
        r.displacement+=delta*area;support+=face.supportVelocity*(dt*area);r.direction+=av;r.weight+=area;
    }
    if(r.weight>0){r.displacement=r.displacement/r.weight;support=support/r.weight;}
    int constraints=0;Point* basis=normals?normals+sideOffsets[p]:nullptr;
    if(r.weight>0)for(int k=sideOffsets[p];k<sideOffsets[p+1];++k){
        bool seen=false;for(int j=sideOffsets[p];j<k;++j)seen=seen||patches[j]==patches[k];
        if(seen)continue;
        Point q;for(int j=k;j<sideOffsets[p+1];++j)if(patches[j]==patches[k])q+=areas[sides[j]];
        q=normalized(q);
        for(int j=0;j<constraints;++j)q=q-basis[j]*dot(q,basis[j]);
        if(magnitude(q)>1e-10)basis[constraints++]=normalized(q);
    }
    Point recession=r.displacement-support;
    for(int j=0;j<constraints;++j){recession=recession-basis[j]*dot(recession,basis[j]);r.direction=r.direction-basis[j]*dot(r.direction,basis[j]);}
    if(constraints==3){recession={};r.direction={};}
    r.displacement=recession+support;r.direction=normalized(r.direction);out[p]=r;
}
constexpr double maximumDistance=std::numeric_limits<double>::max();



struct WallBox {Point lo,hi;bool safe=false;};
constexpr int wallGroupSize=32;
int wallGroupCount(int count){return count/wallGroupSize+(count%wallGroupSize!=0);}
std::size_t wallBoxCount(int count){
    return std::size_t(count)+(count>wallGroupSize?wallGroupCount(count):0);
}

__global__ void wallBoxesKernel(int count,TopologyView t,const Point* points,const int* walls,WallBox* boxes,const int* coordinatesDiffer=nullptr){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count||(coordinatesDiffer&&!*coordinatesDiffer))return;
    WallBox box;const int face=walls[i],begin=t.faceOffsets[face],end=t.faceOffsets[face+1];
    if(end-begin<3){boxes[i]=box;return;}
    box.lo=points[t.facePoints[begin]];box.hi=box.lo;
    const double safe=maximumDistance/8;
    for(int j=begin;j<end;++j){const auto q=points[t.facePoints[j]];
        if(!finite(q)||fabs(q.x)>safe||fabs(q.y)>safe||fabs(q.z)>safe){boxes[i]=box;return;}
        box.lo.x=fmin(box.lo.x,q.x);box.lo.y=fmin(box.lo.y,q.y);box.lo.z=fmin(box.lo.z,q.z);
        box.hi.x=fmax(box.hi.x,q.x);box.hi.y=fmax(box.hi.y,q.y);box.hi.z=fmax(box.hi.z,q.z);
    }
    box.safe=true;boxes[i]=box;
}


// Each enclosing box follows a contiguous run in the existing wall list.
__global__ void wallGroupBoxesKernel(int count,WallBox* boxes,const int* coordinatesDiffer){
    const int group=blockIdx.x*blockDim.x+threadIdx.x;
    if(group>(count-1)/wallGroupSize||(coordinatesDiffer&&!*coordinatesDiffer))return;
    const int begin=group*wallGroupSize;
    WallBox enclosing=boxes[begin];
    const int size=min(wallGroupSize,count-begin);
    for(int j=1;j<size&&enclosing.safe;++j){
        const WallBox member=boxes[begin+j];
        if(!member.safe){enclosing.safe=false;break;}
        enclosing.lo.x=fmin(enclosing.lo.x,member.lo.x);
        enclosing.lo.y=fmin(enclosing.lo.y,member.lo.y);
        enclosing.lo.z=fmin(enclosing.lo.z,member.lo.z);
        enclosing.hi.x=fmax(enclosing.hi.x,member.hi.x);
        enclosing.hi.y=fmax(enclosing.hi.y,member.hi.y);
        enclosing.hi.z=fmax(enclosing.hi.z,member.hi.z);
    }
    boxes[std::size_t(count)+group]=enclosing;
}

void prepareWallBounds(int count,TopologyView topology,const Point* points,const int* walls,
    WallBox* boxes,cudaStream_t stream,const int* coordinatesDiffer=nullptr){
    if(!count)return;
    const int threads=workPlan().faceBlockThreads;
    wallBoxesKernel<<<1+(count-1)/threads,threads,0,stream>>>(count,topology,points,walls,boxes,coordinatesDiffer);
    checked(cudaGetLastError());
    if(count>wallGroupSize){
        const int groups=wallGroupCount(count);
        wallGroupBoxesKernel<<<1+(groups-1)/threads,threads,0,stream>>>(count,boxes,coordinatesDiffer);
        checked(cudaGetLastError());
    }
}

__device__ bool usableWallBox(Point p,const WallBox& box){
    const double safe=maximumDistance/8;
    return box.safe&&finite(p)&&fabs(p.x)<=safe&&fabs(p.y)<=safe&&fabs(p.z)<=safe;
}
__device__ double wallBoxLowerBound(Point p,const WallBox& box,double* squared=nullptr){
    if(!usableWallBox(p,box))return -1;
    const double x=fmax(0.,fmax(box.lo.x-p.x,p.x-box.hi.x));
    const double y=fmax(0.,fmax(box.lo.y-p.y,p.y-box.hi.y));
    const double z=fmax(0.,fmax(box.lo.z-p.z,p.z-box.hi.z));
    if(squared)*squared=x*x+y*y+z*z;
    return nextafter(fmax(x,fmax(y,z)),0.);
}

// Every triangle of the face lies in its box. Round the squared box distance
// down and the squared incumbent up, so equality and overflow retain the face.
__device__ bool wallBoxOutsideRadius(Point centre,const WallBox& box,double radius){
    if(!usableWallBox(centre,box))return false;
    const double x=fmax(0.,fmax(__dsub_rd(box.lo.x,centre.x),__dsub_rd(centre.x,box.hi.x)));
    const double y=fmax(0.,fmax(__dsub_rd(box.lo.y,centre.y),__dsub_rd(centre.y,box.hi.y)));
    const double z=fmax(0.,fmax(__dsub_rd(box.lo.z,centre.z),__dsub_rd(centre.z,box.hi.z)));
    if(fmax(x,fmax(y,z))>radius)return true;
    return __fma_rd(x,x,__fma_rd(y,y,__dmul_rd(z,z)))>__dmul_ru(radius,radius);
}
// One representative bound per group supplies an attainable upper bound for the
// minimum face-box bound. The exact seed is still found by the fine scan.
__device__ double wallSeedCeiling(Point centre,const WallBox* boxes,int count){
    if(count<=wallGroupSize||blockDim.x%warpSize)return maximumDistance;
    const int lane=threadIdx.x%warpSize;
    const int groups=1+(count-1)/wallGroupSize;
    double ceiling=maximumDistance;
    for(int g=lane;g<groups;g+=warpSize){
        const double bound=wallBoxLowerBound(centre,boxes[g*wallGroupSize]);
        if(bound>=0)ceiling=fmin(ceiling,bound);
    }
    for(int offset=warpSize/2;offset;offset/=2)
        ceiling=fmin(ceiling,__shfl_down_sync(0xffffffff,ceiling,offset));
    return __shfl_sync(0xffffffff,ceiling,0);
}

template<class Visit>
__device__ void visitWallCandidates(Point centre,const WallBox* boxes,int count,double ceiling,Visit visit){
    if(count<=wallGroupSize||blockDim.x%warpSize){
        for(int i=threadIdx.x;i<count;i+=blockDim.x)if(visit(i))break;
        return;
    }
    const int lane=threadIdx.x%warpSize;
    const int warps=blockDim.x/warpSize;
    const int groups=1+(count-1)/wallGroupSize;
    bool finished=false;
    for(int base=threadIdx.x/warpSize;base<groups;base+=warpSize*warps){
        const int g=base+lane*warps;
        const bool keep=g<groups && wallBoxLowerBound(centre,boxes[std::size_t(count)+g])<=ceiling;
        unsigned survivors=__ballot_sync(0xffffffff,keep);
        while(survivors){
            const int group=base+(__ffs(survivors)-1)*warps;
            const int i=group*wallGroupSize+lane;
            if(!finished&&i<count)finished=visit(i);
            survivors&=survivors-1;
        }
    }
}

__device__ bool wallTriangleBeyond(Point p,Point a,Point b,Point c,double best){
    if(!(best<maximumDistance))return false;
    constexpr double limit=1e100;
    const auto moderate=[](Point q){return fabs(q.x)<=limit&&fabs(q.y)<=limit&&fabs(q.z)<=limit;};
    if(!moderate(p)||!moderate(a)||!moderate(b)||!moderate(c))return false;
    const Point ab=b-a,ac=c-a,ap=p-a;
    const double lab=dot(ab,ab),lac=dot(ac,ac),nn=dot(cross(ab,ac),cross(ab,ac));
    if(!(nn>1e-6*lab*lac))return false;
    Point q;
    const double d1=dot(ab,ap),d2=dot(ac,ap);
    const Point bp=p-b;const double d3=dot(ab,bp),d4=dot(ac,bp);
    const Point cp=p-c;const double d5=dot(ab,cp),d6=dot(ac,cp);
    const double vc=d1*d4-d3*d2,vb=d5*d2-d1*d6,va=d3*d6-d5*d4;
    if(d1<=0&&d2<=0)q=a;
    else if(d3>=0&&d4<=d3)q=b;
    else if(d6>=0&&d5<=d6)q=c;
    else if(vc<=0&&d1>=0&&d3<=0)q=a+ab*(d1/(d1-d3));
    else if(vb<=0&&d2>=0&&d6<=0)q=a+ac*(d2/(d2-d6));
    else if(va<=0&&d4-d3>=0&&d5-d6>=0)q=b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6)));
    else{const double inverse=1/(va+vb+vc);q=a+ab*(vb*inverse)+ac*(vc*inverse);}
    const double scale=magnitude(ap)+::sqrt(lab)+::sqrt(lac);
    const double estimate=magnitude(p-q);
    return std::isfinite(estimate)&&std::isfinite(scale)&&estimate-1e-7*scale>best;
}

__global__ void findWallSeeds(int count,const Point* centres,int wallCount,const WallBox* boxes,
    WallDistanceResult* output,const int* coordinatesDiffer){
    const int cell=blockIdx.x;
    if(cell>=count||(coordinatesDiffer&&!*coordinatesDiffer))return;
    const Point centre=centres[cell];
    const double ceiling=wallSeedCeiling(centre,boxes,wallCount);
    double nearest=maximumDistance,lower=maximumDistance;
    int seed=INT_MAX,previous=INT_MAX;
    bool regular=true;
    visitWallCandidates(centre,boxes,wallCount,ceiling,[&](int i){
        double squared=0;
        const double bound=wallBoxLowerBound(centre,boxes[i],&squared);
        regular=regular&&bound>=0&&std::isfinite(squared);
        if(bound>=0&&bound<lower){lower=bound;previous=i;}
        if(squared<nearest){nearest=squared;seed=i;}
        return false;
    });
    constexpr unsigned mask=0xffffffffu;
    if(!__all_sync(mask,regular)){nearest=lower;seed=previous;}
    for(int step=warpSize/2;step;step/=2){
        const double other=__shfl_down_sync(mask,nearest,step);
        const int index=__shfl_down_sync(mask,seed,step);
        if(other<nearest||(other==nearest&&index<seed)){nearest=other;seed=index;}
    }
    if(!threadIdx.x)output[cell].invalidFace=seed;
}
__global__ void boundWallSeeds(int count,TopologyView t,const Point* points,const Point* centres,
    const int* walls,WallDistanceResult* output,const int* coordinatesDiffer){
    const int cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell>=count||(coordinatesDiffer&&!*coordinatesDiffer))return;
    const int seed=output[cell].invalidFace;
    double upper=maximumDistance;
    bool invalid=false;
    if(seed!=INT_MAX){
        const int face=walls[seed],begin=t.faceOffsets[face],end=t.faceOffsets[face+1];
        const Point centre=centres[cell];
        for(int j=begin+1;j+1<end;++j){
            const double q=extended::triangleDistance(centre,points[t.facePoints[begin]],
                points[t.facePoints[j]],points[t.facePoints[j+1]]);
            if(!std::isfinite(q))invalid=true;
            else if(q<upper)upper=q;
        }
    }
    output[cell].distance=upper;
    if(invalid)output[cell].invalidFace=~seed;
}
__global__ void wallDistanceKernel(int count,TopologyView t,const Point* points,const Point* centres,
    int wallCount,const int* walls,const WallBox* boxes,WallDistanceResult* output,CoincidentWallDistance reuse={}){
    const int cell=blockIdx.x;if(cell>=count)return;
    if(reuse.coordinatesDiffer && !*reuse.coordinatesDiffer){
        if(!threadIdx.x)output[cell]=reuse.previous[cell];
        return;
    }
    extern __shared__ double distance[];int* invalid=reinterpret_cast<int*>(distance+blockDim.x);


    const Point centre=centres[cell];
    const int prepared=output[cell].invalidFace;
    const bool seedInvalid=prepared<0;
    const int seedWall=seedInvalid?~prepared:prepared;
    double best=output[cell].distance;
    int firstInvalid=INT_MAX;
    visitWallCandidates(centre,boxes,wallCount,nextafter(best,maximumDistance),[&](int i){
        if(wallBoxOutsideRadius(centre,boxes[i],nextafter(best,maximumDistance)))return false;
        // Visit surviving groups in the original order for this lane, including
        // the seed's original position, to retain the first invalid wall.
        if(i==seedWall){
            if(seedInvalid)firstInvalid=i;
            return bool(seedInvalid);
        }
        const int face=walls[i],begin=t.faceOffsets[face],end=t.faceOffsets[face+1];
        for(int j=begin+1;j+1<end;++j){
            if(wallTriangleBeyond(centre,points[t.facePoints[begin]],points[t.facePoints[j]],points[t.facePoints[j+1]],best))continue;
            const double triangle=extended::triangleDistance(centre,points[t.facePoints[begin]],
                points[t.facePoints[j]],points[t.facePoints[j+1]]);
            if(!std::isfinite(triangle)){firstInvalid=i;return true;}
            if(triangle<best)best=triangle;
        }
        return false;
    });
    distance[threadIdx.x]=best;invalid[threadIdx.x]=firstInvalid;__syncthreads();
    for(int active=blockDim.x;active>1;active=(active+1)/2){const int half=(active+1)/2;if(threadIdx.x<active-half){
        if(distance[threadIdx.x+half]<distance[threadIdx.x])distance[threadIdx.x]=distance[threadIdx.x+half];
        if(invalid[threadIdx.x+half]<invalid[threadIdx.x])invalid[threadIdx.x]=invalid[threadIdx.x+half];}__syncthreads();}
    if(!threadIdx.x){WallDistanceResult result;result.distance=wallCount?distance[0]:0;
        if(invalid[0]!=INT_MAX)result.invalidFace=walls[invalid[0]];output[cell]=result;}
}
__global__ void emptyWallDistances(int count,WallDistanceResult* output,CoincidentWallDistance reuse){
    const int cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell<count)output[cell]=(reuse.coordinatesDiffer&&!*reuse.coordinatesDiffer)
        ?reuse.previous[cell]:WallDistanceResult{};
}
void evaluateWallDistances(int count,TopologyView t,const Point* points,const Point* centres,int wallCount,
    const int* walls,const WallBox* boxes,WallDistanceResult* output,cudaStream_t stream,CoincidentWallDistance reuse={}){
    if(!count)return;
    const int width=workPlan().cellBlockThreads,reduce=workPlan().reductionBlockThreads;
    const int blocks=1+(count-1)/width;
    if(!wallCount){
        emptyWallDistances<<<blocks,width,0,stream>>>(count,output,reuse);
        checked(cudaGetLastError());
        return;
    }
    findWallSeeds<<<count,wallGroupSize,0,stream>>>(count,centres,wallCount,boxes,output,reuse.coordinatesDiffer);
    checked(cudaGetLastError());
    boundWallSeeds<<<blocks,width,0,stream>>>(count,t,points,centres,walls,output,reuse.coordinatesDiffer);
    checked(cudaGetLastError());
    wallDistanceKernel<<<count,reduce,reduce*(sizeof(double)+sizeof(int)),stream>>>(count,t,points,centres,
        wallCount,walls,boxes,output,reuse);
    checked(cudaGetLastError());
}
struct MotionControl {double residual=0,tolerance=0;int iterations=0,maximumIterations=0,active=0,errorPoint=INT_MAX;};
template<class Points>
__global__ void weightsKernel(int count,Points inputPoints,const int* offsets,const int* neighbours,const unsigned char* fixed,
    const PointSlide* slide,double* weights,double* total,int* errors,const double* wallStiffness){
    const Point* points=inputPoints;
    const int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=count)return;
    total[p]=0;errors[p]=0;if(fixed[p])return;
    const int mate=slide?slide[p].mate:-1;
    for(int k=offsets[p];k<offsets[p+1];++k){
        if(neighbours[k]==mate){weights[k]=0;continue;}
        const double length=magnitude(points[p]-points[neighbours[k]]);
        if(!(length>0)){weights[k]=0;errors[p]=1;continue;}
        const double stiffness=wallStiffness&&fixed[neighbours[k]]?wallStiffness[neighbours[k]]:1;
        weights[k]=stiffness/(length*length);total[p]+=weights[k];}
    total[std::size_t(count)+p]=total[p]>0?1/total[p]:0;
}
template<class Boundary,class Tolerance>
__global__ void initializeMotion(int count,Boundary inputBoundary,const unsigned char* fixed,Point* displacement,
    const int* preErrors,int* errors,MotionControl* control,double tolerance,int maximumIterations,Tolerance inputTolerance){
    const Point* boundary=inputBoundary;const double* deviceTolerance=inputTolerance;
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(!p){*control={};control->tolerance=deviceTolerance?*deviceTolerance:tolerance;control->maximumIterations=maximumIterations;control->active=count>0&&maximumIterations>0;}
    if(p<count){displacement[p]=fixed[p]?boundary[p]:Point{};errors[p]=preErrors[p];}
}


__device__ inline double motionDot(Point a,Point b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline Point slideMotion(Point v,const PointSlide* slide,int p){
    if(!slide)return v;const PointSlide s=slide[p];
    return s.kind==1?v-s.axis*motionDot(v,s.axis):s.kind==2?s.axis*motionDot(v,s.axis):v;
}
__device__ inline int motionMate(const PointSlide* slide,int p){return slide?slide[p].mate:-1;}
__device__ inline double motionDiagonal(const double* total,const PointSlide* slide,int p){
    const int mate=motionMate(slide,p);return mate<0?total[p]:total[p]+total[mate];
}
__device__ inline double inverseMotionDiagonal(int count,const double* total,const PointSlide* slide,int p){
    return motionMate(slide,p)<0?total[std::size_t(count)+p]:1/motionDiagonal(total,slide,p);
}
__device__ inline Point motionRow(int p,const int* offsets,const int* neighbours,const double* weights,const double* total,
    const PointSlide* slide,const Point* displacement){
    Point sum;for(int k=offsets[p];k<offsets[p+1];++k)sum+=displacement[neighbours[k]]*weights[k];
    return slideMotion(sum-displacement[p]*total[p],slide,p);
}
inline std::size_t motionSharedBytes(int threads){return 2*((threads+31)/32)*sizeof(double);}
template<bool WithMaximum>
__device__ __forceinline__ void motionWarp(double& sum,double& maximum,int count){
    const int lane=threadIdx.x&31;
    const int width=min(32,int(blockDim.x)-int(threadIdx.x)+lane);
    const unsigned mask=0xffffffffu>>(32-width);
    for(int offset=16;offset;offset>>=1){
        const double right=__shfl_down_sync(mask,sum,offset);
        if(lane+offset<count)sum+=right;
        if constexpr(WithMaximum){
            const double other=__shfl_down_sync(mask,maximum,offset);
            if(lane+offset<count&&maximum<other)maximum=other;
        }
    }
}
template<bool WithMaximum>
__device__ __forceinline__ void reduceMotion(double* shared,double sum,double maximum,double* partial){
    const int warp=threadIdx.x/32,lane=threadIdx.x%32,warps=(blockDim.x+31)/32;
    motionWarp<WithMaximum>(sum,maximum,min(32,int(blockDim.x)-32*warp));
    if(!lane){
        shared[warp]=sum;
        if constexpr(WithMaximum)shared[warps+warp]=maximum;
    }
    __syncthreads();
    if(!warp){
        sum=lane<warps?shared[lane]:0;
        if constexpr(WithMaximum)maximum=lane<warps?shared[warps+lane]:0;
        motionWarp<WithMaximum>(sum,maximum,warps);
        if(!lane){
            partial[2*blockIdx.x]=sum;
            if constexpr(WithMaximum)partial[2*blockIdx.x+1]=maximum;
        }
    }
}
template<bool WithMaximum>
__device__ __forceinline__ void gatherMotion(const double* partial,double* aggregate,double& sum,double& maximum){
    const int lane=threadIdx.x;
    if(lane<32){
        const int width=min(32,int(blockDim.x));
        double total=0,largest=0;
        for(int b=lane;b<gridDim.x;b+=width){
            total+=partial[2*b];
            if constexpr(WithMaximum)if(largest<partial[2*b+1])largest=partial[2*b+1];
        }
        motionWarp<WithMaximum>(total,largest,width);
        if(!lane){
            aggregate[0]=total;
            if constexpr(WithMaximum)aggregate[1]=largest;
        }
    }
    __syncthreads();
    sum=aggregate[0];
    if constexpr(WithMaximum)maximum=aggregate[1];
}
template<bool Multi>
__device__ __forceinline__ void motionIterations(int count,const int* offsets,const int* neighbours,const double* weights,const double* total,
    const unsigned char* fixed,const PointSlide* slide,Point* displacement,Point* residual,Point* direction,Point* product,double* partial,int* errors,MotionControl* control,int* remaining){
    auto grid=cooperative_groups::this_grid();const int index=blockIdx.x*blockDim.x+threadIdx.x,stride=blockDim.x*gridDim.x;
    extern __shared__ double shared[];
    __shared__ double aggregate[2];
    double* first=partial;double* second=partial+2*gridDim.x;
    const double tolerance=control->tolerance;const int maximumIterations=control->maximumIterations;
    double rz=0,metric=0;
    {
        double local=0,largest=0;
        for(int p=index;p<count;p+=stride){
            residual[p]=Point{};direction[p]=Point{};
            if(fixed[p])continue;
            const int mate=motionMate(slide,p);
            if(errors[p]){atomicMin(&control->errorPoint,p);continue;}
            const double diagonal=motionDiagonal(total,slide,p);
            if(!(diagonal>0)||!isfinite(diagonal)){
                errors[p]=2;atomicMin(&control->errorPoint,p);continue;
            }
            Point r=motionRow(p,offsets,neighbours,weights,total,slide,displacement);
            if(mate>=0)r=r+motionRow(mate,offsets,neighbours,weights,total,slide,displacement);
            const Point z=r/diagonal;
            if(!finite(z)){errors[p]=2;atomicMin(&control->errorPoint,p);continue;}
            residual[p]=r;direction[p]=z;if(mate<0||p<mate)local+=motionDot(r,z);
            const double squared=motionDot(z,z);if(largest<squared)largest=squared;
        }
        reduceMotion<true>(shared,local,::sqrt(largest),second);
    }
    grid.sync();
    gatherMotion<true>(second,aggregate,rz,metric);
    int iterations=0;
    bool active=*(volatile int*)&control->errorPoint==INT_MAX&&maximumIterations>0&&!(metric<=tolerance);
    if constexpr(Multi){
        if(!index&&!active)atomicSub(remaining,1);
        grid.sync();
    }
    const volatile int* pending=remaining;
    while(Multi?*pending>0:active){
        double local=0;
        if(active)for(int p=index;p<count;p+=stride){
            if(fixed[p])continue;
            Point sum;for(int k=offsets[p];k<offsets[p+1];++k)sum+=direction[neighbours[k]]*weights[k];
            const Point d=direction[p],q=d*total[p]-sum;product[p]=q;local+=motionDot(d,q);
        }
        if(active)reduceMotion<false>(shared,local,0,first);
        grid.sync();
        double next=0,largest=0;
        if(active){
            double dq=0,unused=0;gatherMotion<false>(first,aggregate,dq,unused);
            const double alpha=rz/dq;
            for(int p=index;p<count;p+=stride){
                if(fixed[p])continue;
                const int mate=motionMate(slide,p);
                Point step=slideMotion(product[p],slide,p);if(mate>=0)step=step+slideMotion(product[mate],slide,mate);
                const Point u=displacement[p]+direction[p]*alpha,r=residual[p]-step*alpha,z=r*inverseMotionDiagonal(count,total,slide,p);
                displacement[p]=u;residual[p]=r;
                if(!finite(u)||!finite(z)){errors[p]=2;atomicMin(&control->errorPoint,p);continue;}
                if(mate<0||p<mate)next+=motionDot(r,z);const double squared=motionDot(z,z);if(largest<squared)largest=squared;
            }
            reduceMotion<true>(shared,next,::sqrt(largest),second);
        }
        grid.sync();
        if(active){
            double rzNext=0;gatherMotion<true>(second,aggregate,rzNext,metric);
            ++iterations;
            active=*(volatile int*)&control->errorPoint==INT_MAX&&!(metric<=tolerance)&&iterations<maximumIterations;
            if(active){
                const double beta=rzNext/rz;
                for(int p=index;p<count;p+=stride)if(!fixed[p])direction[p]=residual[p]*inverseMotionDiagonal(count,total,slide,p)+direction[p]*beta;
            }
            rz=rzNext;
            if constexpr(Multi){
                if(!index&&!active)atomicSub(remaining,1);
            }
        }
        if(Multi||active)grid.sync();
    }
    if(!index){control->residual=metric;control->iterations=iterations;control->active=0;}
}
__global__ void solveMotion(int count,const int* offsets,const int* neighbours,const double* weights,const double* total,
    const unsigned char* fixed,const PointSlide* slide,Point* displacement,Point* residual,Point* direction,Point* product,double* partial,int* errors,MotionControl* control){
    motionIterations<false>(count,offsets,neighbours,weights,total,fixed,slide,displacement,residual,direction,product,partial,errors,control,nullptr);
}

struct SweepMotionBatch {
    const HarmonicSweepDeviceProblem* input;
    const HarmonicSweepStatus* state;
    int* remaining;
    int first;
    int width;
    __device__ int lane()const{return (state->mode-first)%width;}
};
__global__ void prepareSweepMotionBatch(int count,SweepMotionBatch batch,const int* preErrors,const unsigned char* fixed,
    Point* displacement,int* errors,MotionControl* control,int limit){
    if(batch.lane()||batch.state->error)return;
    const int group=blockIdx.y,col=batch.state->mode+group,p=blockDim.x*blockIdx.x+threadIdx.x;
    if(p==0){
        if(!group)*batch.remaining=batch.width;
        auto& progress=control[group];progress={};
        progress.tolerance=batch.input->harmonicTolerance;
        progress.maximumIterations=col<batch.input->columns?limit:0;
    }
    if(p<count){
        const int at=group*count+p;errors[at]=preErrors[p];
        Point value{};
        if(fixed[p]&&col<batch.input->columns){
            const auto mode=batch.input->modes[col];
            if(p==mode.point||p==mode.partner)value=mode.displacement;
        }
        displacement[at]=value;
    }
}
__global__ void solveSweepMotionBatch(int count,const int* offsets,const int* neighbours,const double* weights,const double* total,
    const unsigned char* fixed,const PointSlide* slide,Point* displacement,Point* residual,Point* direction,Point* product,double* partial,int* errors,MotionControl* control,SweepMotionBatch batch){
    if(batch.lane()||batch.state->error)return;
    const int group=blockIdx.y,base=count*group;
    motionIterations<true>(count,offsets,neighbours,weights,total,fixed,slide,displacement+base,residual+base,
        direction+base,product+base,partial+4*gridDim.x*group,errors+base,control+group,batch.remaining);
}
__global__ void publishSweepMotion(int count,SweepMotionBatch batch,const unsigned char* fixed,const Point* displacement,
    const MotionControl* control,const int* errors,const Point* old,Point* result,HarmonicDeviceStatus* status){
    if(batch.state->error)return;
    const int lane=batch.lane(),p=blockIdx.x*blockDim.x+threadIdx.x,off=count*lane;
    const auto c=control[lane];
    if(!p){
        HarmonicDeviceStatus report;report.residual=c.residual;report.iterations=c.iterations;
        if(c.errorPoint!=INT_MAX){report.errorPoint=c.errorPoint;report.errorKind=errors[off+c.errorPoint];}
        *status=report;
    }
    if(p<count){
        const auto original=old[p],u=displacement[off+p];
        result[p]=c.errorPoint!=INT_MAX?original:fixed[p]?u:(original+u)-original;
    }
}
template<class Kernel> int cooperativeBlocks(Kernel kernel,int requested,int threads,std::size_t shared=0){
    int perSm=0,device=0,sms=0;checked(cudaGetDevice(&device));checked(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device));
    checked(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&perSm,kernel,threads,shared));
    return std::max(1,std::min(requested,perSm*sms));
}
template<class Points,class Boundary>
__global__ void publishMotion(int count,Points inputPoints,const Point* displacement,Boundary inputBoundary,
    const unsigned char* fixed,bool represented,Point* result,const MotionControl* control){
    const Point* points=inputPoints;const Point* boundary=inputBoundary;
    const int p=blockIdx.x*blockDim.x+threadIdx.x;if(p>=count)return;
    if(control->errorPoint!=INT_MAX){result[p]=points[p];return;}


    const Point original=points[p];const Point prescribed=represented&&fixed[p]?boundary[p]:Point{};
    result[p]=original+displacement[p];
    if(represented){result[p]=result[p]-original;if(fixed[p])result[p]=prescribed;}
 }
__global__ void publishMotionStatus(const MotionControl* control,const int* errors,HarmonicDeviceStatus* output){
    if(blockIdx.x||threadIdx.x)return;
    HarmonicDeviceStatus result;result.residual=control->residual;result.iterations=control->iterations;
    if(control->errorPoint!=INT_MAX){result.errorPoint=control->errorPoint;result.errorKind=errors[result.errorPoint];}
    *output=result;
}
}
struct ResidentPolyhedralGeometry::Implementation {
    int faces=0,cells=0,wallCount=0;Topology cached;std::vector<int> cachedWalls;
    Array<int> faceOffsets,facePoints,cellOffsets,cellFaces,cellSigns,vertexOffsets,vertices,walls;
    Array<FaceResult> face;
    Array<CellResult> cell;
    Array<Point> area,centre;
    Array<WallDistanceResult> distance;
    Array<WallBox> boxes;
    Array<SweepResult> sweptFaces;
    TopologyView topology{};
    const int* wallFaces=nullptr;
    void reserveFields(){
        face.reserve(faces);area.reserve(faces);sweptFaces.reserve(faces);
        cell.reserve(cells);centre.reserve(cells);distance.reserve(cells);boxes.reserve(wallBoxCount(wallCount));
    }
};
ResidentPolyhedralGeometry::ResidentPolyhedralGeometry(const Topology& topology,const std::vector<int>& walls)
    :data_(new Implementation){configure(topology,walls,nullptr);}
ResidentPolyhedralGeometry::ResidentPolyhedralGeometry(const ResidentPolyhedralGeometry& owner,bool withWalls)
    :data_(new Implementation){
    auto& d=*data_;const auto& base=*owner.data_;
    d.faces=base.faces;d.cells=base.cells;d.topology=base.topology;
    if(withWalls){d.wallCount=base.wallCount;d.wallFaces=base.wallFaces;}
    d.reserveFields();
}
void ResidentPolyhedralGeometry::configure(const Topology& topology,const std::vector<int>& walls,PinnedTransferQueue* transfer){
    auto& d=*data_;
    d.faces=topology.faceOffsets.empty()?0:int(topology.faceOffsets.size()-1);
    d.cells=topology.cellOffsets.empty()?0:int(topology.cellOffsets.size()-1);
    d.wallCount=int(walls.size());



    const auto upload=[&](auto& target,const auto& values){
        if(transfer){target.upload(values,*transfer);return;}
        target.reserve(values.size());
        if(!values.empty())checked(cudaMemcpy(target.pointer,values.data(),
            values.size()*sizeof(values[0]),cudaMemcpyHostToDevice));
    };
#define FIELD(name) if(d.cached.name!=topology.name){upload(d.name,topology.name);d.cached.name=topology.name;}
    FIELD(faceOffsets);FIELD(facePoints);FIELD(cellOffsets);FIELD(cellFaces);
    FIELD(cellSigns);FIELD(vertexOffsets);FIELD(vertices);
#undef FIELD
    if(d.cachedWalls!=walls){upload(d.walls,walls);d.cachedWalls=walls;}
    d.topology={d.faceOffsets.pointer,d.facePoints.pointer,d.cellOffsets.pointer,d.cellFaces.pointer,
        d.cellSigns.pointer,d.vertexOffsets.pointer,d.vertices.pointer};
    d.wallFaces=d.walls.pointer;
    d.reserveFields();
    if(!transfer)checked(cudaStreamSynchronize(nullptr));
}
ResidentPolyhedralGeometry::~ResidentPolyhedralGeometry()=default;
PolyhedralGeometryDeviceView ResidentPolyhedralGeometry::view() const {
    const auto& d=*data_;
    return {d.faces,d.cells,d.topology,d.face.pointer,d.cell.pointer,d.area.pointer,
        d.centre.pointer,d.distance.pointer,d.sweptFaces.pointer};
}
void ResidentPolyhedralGeometry::rebuild(const Point* points,void* streamHandle,CoincidentWallDistance reuse){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(streamHandle);const auto t=d.topology;
    if(d.faces){
        rebuildFacesKernel<<<(d.faces+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,stream>>>(d.faces,t,points,d.face.pointer,d.area.pointer);
        checked(cudaGetLastError());
    }
    if(d.cells){
        if(d.wallCount){
            prepareWallBounds(d.wallCount,t,points,d.wallFaces,d.boxes.pointer,stream,reuse.coordinatesDiffer);
        }
        rebuildCellsKernel<<<(d.cells+workPlan().cellBlockThreads-1)/workPlan().cellBlockThreads,workPlan().cellBlockThreads,0,stream>>>(d.cells,t,points,d.area.pointer,d.cell.pointer,d.centre.pointer);
        checked(cudaGetLastError());
        evaluateWallDistances(d.cells,t,points,d.centre.pointer,d.wallCount,
            d.wallFaces,d.boxes.pointer,d.distance.pointer,stream,reuse);
    }
}
void ResidentPolyhedralGeometry::sweep(const Point* old,const Point* endpoint,void* streamHandle){
    auto& d=*data_;
    if(d.faces){
        sweepKernel<<<(d.faces+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,static_cast<cudaStream_t>(streamHandle)>>>(
            d.faces,d.topology,old,endpoint,d.sweptFaces.pointer);
        checked(cudaGetLastError());
    }
}
namespace {
__global__ void resetTrajectory(TrajectoryStatus* status,int cells){
    if(!threadIdx.x&&!blockIdx.x){*status={};status->firstFailure=cells;}
}
__global__ void movingTrajectory(int count,const Point* old,const Point* endpoint,TrajectoryStatus* status){
    const int p=blockIdx.x*blockDim.x+threadIdx.x;
    if(p<count&&magnitude(endpoint[p]-old[p])>0)atomicExch(&status->moving,1);
}
struct TrajectoryRecorder {
    TrajectoryCellDiagnostic* diagnostic;
    __device__ void operator()(double value,double limit,TrajectoryWarning kind)const{
        if(!diagnostic->count)diagnostic->first={value,limit,kind};
        ++diagnostic->count;
    }
};
__global__ void certifyTrajectory(int cells,TopologyView topology,const Point* old,const Point* endpoint,
    TrajectoryStatus* status,TrajectoryFailure* failure,TrajectoryCellDiagnostic* diagnostics){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=cells)return;
    diagnostics[c]={};failure[c]=TrajectoryFailure::None;
    if(!status->moving)return;
    const auto result=certifyLinearCell(c,topology,old,endpoint,TrajectoryRecorder{diagnostics+c});
    failure[c]=result;if(result!=TrajectoryFailure::None)atomicMin(&status->firstFailure,c);
}
__global__ void finishTrajectory(int cells,TrajectoryStatus* status,const TrajectoryFailure* failures,TrajectoryCellDiagnostic* diagnostics){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;


    if(c<cells&&c>status->firstFailure)diagnostics[c]={};
    if(!c)status->failure=status->firstFailure<cells?failures[status->firstFailure]:TrajectoryFailure::None;
}
}
struct ResidentLinearTrajectory::Implementation {
    int points=0,cells=0;
    Array<int> faceOffsets,facePoints,cellOffsets,cellFaces,cellSigns,vertexOffsets,vertices;
    TopologyView topology{};
    Array<TrajectoryStatus> status;Array<TrajectoryFailure> failure;
    Array<TrajectoryCellDiagnostic> diagnostics;
};
ResidentLinearTrajectory::ResidentLinearTrajectory(PolyhedralGeometryDeviceView owner,int pointCount):data_(new Implementation){
    if(pointCount<0)throw std::invalid_argument("negative trajectory point count");
    auto& d=*data_;d.points=pointCount;d.cells=owner.cells;d.topology=owner.topology;
    d.status.reserve(1);d.failure.reserve(d.cells);d.diagnostics.reserve(d.cells);
}
ResidentLinearTrajectory::ResidentLinearTrajectory(const Topology& topology,int pointCount):data_(new Implementation){
    if(pointCount<0)throw std::invalid_argument("negative trajectory point count");
    auto& d=*data_;d.points=pointCount;d.cells=topology.cellOffsets.empty()?0:int(topology.cellOffsets.size()-1);
    const auto upload=[](auto& target,const auto& source){
        target.reserve(source.size());if(!source.empty())checked(cudaMemcpy(target.pointer,source.data(),source.size()*sizeof(source[0]),cudaMemcpyHostToDevice));
    };
#define FIELD(name) upload(d.name,topology.name)
    FIELD(faceOffsets);FIELD(facePoints);FIELD(cellOffsets);FIELD(cellFaces);FIELD(cellSigns);FIELD(vertexOffsets);FIELD(vertices);
#undef FIELD
    d.topology={d.faceOffsets.pointer,d.facePoints.pointer,d.cellOffsets.pointer,d.cellFaces.pointer,
        d.cellSigns.pointer,d.vertexOffsets.pointer,d.vertices.pointer};
    d.status.reserve(1);d.failure.reserve(d.cells);d.diagnostics.reserve(d.cells);
    checked(cudaStreamSynchronize(nullptr));
}
ResidentLinearTrajectory::~ResidentLinearTrajectory()=default;
TrajectoryDeviceView ResidentLinearTrajectory::view()const{
    const auto& d=*data_;return {d.cells,d.status.pointer,d.failure.pointer,d.diagnostics.pointer};
}
void ResidentLinearTrajectory::evaluate(const Point* old,const Point* endpoint,void* streamHandle){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(streamHandle);
    resetTrajectory<<<1,1,0,stream>>>(d.status.pointer,d.cells);checked(cudaGetLastError());
    if(d.points){movingTrajectory<<<(d.points+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,stream>>>(d.points,old,endpoint,d.status.pointer);checked(cudaGetLastError());}
    if(d.cells){certifyTrajectory<<<(d.cells+workPlan().cellBlockThreads-1)/workPlan().cellBlockThreads,workPlan().cellBlockThreads,0,stream>>>(d.cells,d.topology,old,endpoint,
        d.status.pointer,d.failure.pointer,d.diagnostics.pointer);checked(cudaGetLastError());}
    finishTrajectory<<<std::max(1,(d.cells+workPlan().cellBlockThreads-1)/workPlan().cellBlockThreads),workPlan().cellBlockThreads,0,stream>>>(d.cells,d.status.pointer,d.failure.pointer,d.diagnostics.pointer);
    checked(cudaGetLastError());
}
#include "ResidentGeometryBoundary.cuh"
#include "ResidentStageGeometry.cuh"
#include "ResidentSurfaceGeometry.cuh"
#include "ResidentSurfaceSeams.cuh"
#include "ResidentWallMatching.cuh"
struct PolyhedralGeometry::Implementation {
    cudaStream_t stream=nullptr;PinnedTransferQueue transfer;Topology cached;
    std::unique_ptr<ResidentPolyhedralGeometry> resident;
    Topology residentTopology;std::vector<int> residentWalls;
    struct RebuildCache {
        Topology topology;std::vector<Point> points;std::vector<int> walls;RebuildResult result;std::size_t bytes=0;std::uint64_t hash=0;
    };



    using CacheList=std::list<RebuildCache>;
    CacheList rebuildCache;std::unordered_multimap<std::uint64_t,CacheList::iterator> cacheIndex;std::size_t cacheBytes=0;
    static constexpr std::size_t cacheBudget=64u*1024u*1024u;
    static bool sameTopology(const Topology& a,const Topology& b){
        return a.faceOffsets==b.faceOffsets&&a.facePoints==b.facePoints&&a.cellOffsets==b.cellOffsets&&a.cellFaces==b.cellFaces
            &&a.cellSigns==b.cellSigns&&a.vertexOffsets==b.vertexOffsets&&a.vertices==b.vertices;
    }
    static std::uint64_t queryHash(const Topology& t,const std::vector<Point>& points,const std::vector<int>& walls){
        std::uint64_t hash=14695981039346656037ull;
        const auto bytes=[&](const void* data,std::size_t count){const auto* p=static_cast<const unsigned char*>(data);
            for(std::size_t i=0;i<count;++i){hash^=p[i];hash*=1099511628211ull;}};
        for(const auto* field:{&t.faceOffsets,&t.facePoints,&t.cellOffsets,&t.cellFaces,&t.cellSigns,&t.vertexOffsets,&t.vertices,&walls}){
            const auto count=field->size();bytes(&count,sizeof(count));bytes(field->data(),count*sizeof(int));}
        bytes(points.data(),points.size()*sizeof(Point));return hash;
    }
    bool findRebuild(std::uint64_t hash,const Topology& t,const std::vector<Point>& p,const std::vector<int>& walls,RebuildResult& result){
        const auto range=cacheIndex.equal_range(hash);
        for(auto slot=range.first;slot!=range.second;++slot){auto i=slot->second;
            if(i->points.size()!=p.size()||i->walls!=walls||!sameTopology(i->topology,t))continue;
            static_assert(sizeof(Point)==3*sizeof(double),"packed geometry point required");
            if(!p.empty()&&std::memcmp(i->points.data(),p.data(),p.size()*sizeof(Point)))continue;
            result=i->result;rebuildCache.splice(rebuildCache.begin(),rebuildCache,i);return true;
        }return false;
    }
    void rememberRebuild(std::uint64_t hash,const Topology& t,const std::vector<Point>& p,const std::vector<int>& walls,const RebuildResult& result){
        const std::size_t bytes=(t.faceOffsets.size()+t.facePoints.size()+t.cellOffsets.size()+t.cellFaces.size()+t.cellSigns.size()
            +t.vertexOffsets.size()+t.vertices.size()+walls.size())*sizeof(int)+p.size()*sizeof(Point)+result.faces.size()*sizeof(FaceResult)
            +result.cells.size()*sizeof(CellResult)+result.distance.size()*sizeof(WallDistanceResult)+sizeof(RebuildCache)+64;
        if(bytes>cacheBudget)return;
        while(!rebuildCache.empty()&&cacheBytes+bytes>cacheBudget){
            const auto last=std::prev(rebuildCache.end());const auto range=cacheIndex.equal_range(last->hash);
            for(auto i=range.first;i!=range.second;++i)if(i->second==last){cacheIndex.erase(i);break;}
            cacheBytes-=last->bytes;rebuildCache.erase(last);}
        rebuildCache.push_front({t,p,walls,result,bytes,hash});
        try{cacheIndex.emplace(hash,rebuildCache.begin());}catch(...){rebuildCache.pop_front();throw;}
        cacheBytes+=bytes;
    }
    Array<int> faceOffsets,facePoints,cellOffsets,cellFaces,cellSigns,vertexOffsets,vertices;
    Array<SurfaceEdge> edges;Array<EdgeResult> edgeResult;
    Array<BoundaryMotionFace> motionFaces;Array<BoundaryMotionPoint> motionPoints;
    Array<int> motionOffsets,motionIncident,sideOffsets,sideIncident,sidePatch;Array<Point> sideNormals;
    Array<WallBox> wallBoxes;
    Array<Point> points,endpoint,area,centres;Array<int> walls;Array<WallDistanceResult> distance;Array<FaceResult> faceResult;Array<CellResult> cellResult;Array<SweepResult> sweepResult;
    Implementation(){checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));transfer.bind(stream);}
    ~Implementation(){transfer.discard();if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}}
    void topology(const Topology& t){
#define FIELD(name) if(cached.name!=t.name){name.upload(t.name,transfer);cached.name=t.name;}
        FIELD(faceOffsets) FIELD(facePoints)

        if(!t.cellOffsets.empty()){FIELD(cellOffsets) FIELD(cellFaces) FIELD(cellSigns) FIELD(vertexOffsets) FIELD(vertices)}
#undef FIELD
    }
    void prepareWallBoxes(int count){
        wallBoxes.reserve(wallBoxCount(count));
        prepareWallBounds(count,view(),points.pointer,walls.pointer,wallBoxes.pointer,stream);
    }
    TopologyView view()const{return {faceOffsets.pointer,facePoints.pointer,cellOffsets.pointer,cellFaces.pointer,cellSigns.pointer,vertexOffsets.pointer,vertices.pointer};}
};
PolyhedralGeometry::PolyhedralGeometry():data_(new Implementation){}
PolyhedralGeometry::~PolyhedralGeometry()=default;
RebuildResult PolyhedralGeometry::rebuild(const Topology& t,const std::vector<Point>& points,const std::vector<int>& walls){
    auto& d=*data_;RebuildResult out;const auto hash=d.queryHash(t,points,walls);if(d.findRebuild(hash,t,points,walls,out))return out;
    PinnedTransferQueue::Operation operation(d.transfer);
    if(!d.resident||!d.sameTopology(d.residentTopology,t)||d.residentWalls!=walls){
        if(!d.resident)d.resident.reset(new ResidentPolyhedralGeometry(t,walls));
        else d.resident->configure(t,walls,&d.transfer);
        d.residentTopology=t;d.residentWalls=walls;
    }
    d.points.upload(points,d.transfer);
    d.resident->rebuild(d.points.pointer,d.stream);const auto device=d.resident->view();
    out.faces.resize(device.faces);out.cells.resize(device.cells);out.distance.resize(device.cells);
    d.transfer.download(out.faces.data(),device.face,out.faces.size()*sizeof(FaceResult));
    d.transfer.download(out.cells.data(),device.cell,out.cells.size()*sizeof(CellResult));
    d.transfer.download(out.distance.data(),device.distance,out.distance.size()*sizeof(WallDistanceResult));
    d.transfer.finish();d.rememberRebuild(hash,t,points,walls,out);return out;
}
namespace {
struct MotionIncidence {std::vector<int> offsets,incident,sideOffsets,sideIncident,sidePatch;};
MotionIncidence motionIncidence(const Topology& t,int count,const std::vector<int>& faces,
    const std::vector<int>& sideFaces){
    if(count<0||t.faceOffsets.size()!=sideFaces.size()+1)
        throw std::invalid_argument("boundary motion topology shape mismatch");


    std::vector<int> offsets(count+1,0),sideOffsets(count+1,0);
    for(int f:faces)for(int k=t.faceOffsets[f];k<t.faceOffsets[f+1];++k)++offsets[t.facePoints[k]+1];
    for(std::size_t f=0;f<sideFaces.size();++f)if(sideFaces[f]>=0)for(int k=t.faceOffsets[f];k<t.faceOffsets[f+1];++k)++sideOffsets[t.facePoints[k]+1];
    for(int p=1;p<=count;++p){offsets[p]+=offsets[p-1];sideOffsets[p]+=sideOffsets[p-1];}
    std::vector<int> incident(offsets.back()),sideIncident(sideOffsets.back()),sidePatch(sideOffsets.back()),cursor=offsets,sideCursor=sideOffsets;
    for(std::size_t i=0;i<faces.size();++i)for(int k=t.faceOffsets[faces[i]];k<t.faceOffsets[faces[i]+1];++k)incident[cursor[t.facePoints[k]]++]=i;
    for(std::size_t f=0;f<sideFaces.size();++f)if(sideFaces[f]>=0)for(int k=t.faceOffsets[f];k<t.faceOffsets[f+1];++k){
        const int slot=sideCursor[t.facePoints[k]]++;sideIncident[slot]=f;sidePatch[slot]=sideFaces[f];}
    return {std::move(offsets),std::move(incident),std::move(sideOffsets),std::move(sideIncident),std::move(sidePatch)};
}
}
std::vector<BoundaryMotionPoint> PolyhedralGeometry::boundaryMotion(const Topology& t,int count,const std::vector<Point>& areas,
    const std::vector<BoundaryMotionFace>& faces,const std::vector<int>& sideFaces,double interval){
    if(count<0||sideFaces.size()!=areas.size()||t.faceOffsets.size()!=areas.size()+1)
        throw std::invalid_argument("boundary motion topology shape mismatch");
    std::vector<int> identities;identities.reserve(faces.size());for(const auto& face:faces)identities.push_back(face.face);
    const auto rows=motionIncidence(t,count,identities,sideFaces);
    const auto& offsets=rows.offsets;const auto& incident=rows.incident;
    const auto& sideOffsets=rows.sideOffsets;const auto& sideIncident=rows.sideIncident;
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfer);d.area.upload(areas,d.transfer);d.motionFaces.upload(faces,d.transfer);
    d.motionOffsets.upload(offsets,d.transfer);d.motionIncident.upload(incident,d.transfer);d.sideOffsets.upload(sideOffsets,d.transfer);d.sideIncident.upload(sideIncident,d.transfer);d.sidePatch.upload(rows.sidePatch,d.transfer);
    d.sideNormals.reserve(sideIncident.size());d.motionPoints.reserve(count);
    if(count)boundaryMotionKernel<<<(count+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,d.stream>>>(count,
        BoundaryMotionDeviceInput{d.area.pointer,d.motionFaces.pointer,interval},d.motionOffsets.pointer,d.motionIncident.pointer,
        d.sideOffsets.pointer,d.sideIncident.pointer,d.sidePatch.pointer,d.sideNormals.pointer,d.motionPoints.pointer);
    std::vector<BoundaryMotionPoint> out;d.motionPoints.download(out,count,d.transfer);d.transfer.finish();return out;
}
std::vector<FaceResult> PolyhedralGeometry::faces(const Topology& t,const std::vector<Point>& p){
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfer);d.topology(t);d.points.upload(p,d.transfer);
    const int count=t.faceOffsets.empty()?0:int(t.faceOffsets.size()-1);d.faceResult.reserve(count);
    if(count)facesKernel<<<(count+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,d.stream>>>(count,d.view(),d.points.pointer,d.faceResult.pointer);
    std::vector<FaceResult> result;d.faceResult.download(result,count,d.transfer);d.transfer.finish();return result;
}
std::vector<CellResult> PolyhedralGeometry::cells(const Topology& t,const std::vector<Point>& p,const std::vector<Point>& area){
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfer);d.topology(t);d.points.upload(p,d.transfer);d.area.upload(area,d.transfer);
    const int count=t.cellOffsets.empty()?0:int(t.cellOffsets.size()-1);d.cellResult.reserve(count);
    if(count)cellsKernel<<<(count+workPlan().cellBlockThreads-1)/workPlan().cellBlockThreads,workPlan().cellBlockThreads,0,d.stream>>>(count,d.view(),d.points.pointer,d.area.pointer,d.cellResult.pointer);
    std::vector<CellResult> result;d.cellResult.download(result,count,d.transfer);d.transfer.finish();return result;
}
std::vector<WallDistanceResult> PolyhedralGeometry::wallDistance(const Topology& t,const std::vector<Point>& p,
    const std::vector<Point>& centres,const std::vector<int>& walls){
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfer);d.topology(t);d.points.upload(p,d.transfer);
    d.centres.upload(centres,d.transfer);d.walls.upload(walls,d.transfer);const int count=centres.size();d.distance.reserve(count);
    if(count)d.prepareWallBoxes(walls.size());
    evaluateWallDistances(count,d.view(),d.points.pointer,d.centres.pointer,walls.size(),
        d.walls.pointer,d.wallBoxes.pointer,d.distance.pointer,d.stream);
    std::vector<WallDistanceResult> result;d.distance.download(result,count,d.transfer);d.transfer.finish();return result;
}
std::vector<SweepResult> PolyhedralGeometry::sweep(const Topology& t,const std::vector<Point>& p,const std::vector<Point>& endpoint){
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfer);d.topology(t);d.points.upload(p,d.transfer);d.endpoint.upload(endpoint,d.transfer);
    const int count=t.faceOffsets.empty()?0:int(t.faceOffsets.size()-1);d.sweepResult.reserve(count);
    if(count)sweepKernel<<<(count+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,d.stream>>>(count,d.view(),d.points.pointer,d.endpoint.pointer,d.sweepResult.pointer);
    std::vector<SweepResult> result;d.sweepResult.download(result,count,d.transfer);d.transfer.finish();return result;
}
std::vector<EdgeResult> PolyhedralGeometry::surfaceEdges(const Topology& t,const std::vector<Point>& old,const std::vector<Point>& end,
    const std::vector<SurfaceEdge>& edges,bool empty,int segments,double scale){
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfer);d.topology(t);d.points.upload(old,d.transfer);
    d.endpoint.upload(end,d.transfer);d.edges.upload(edges,d.transfer);const int count=edges.size();d.edgeResult.reserve(count);
    if(count)surfaceEdgesKernel<<<(count+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,d.stream>>>(count,d.view(),d.points.pointer,d.endpoint.pointer,d.edges.pointer,empty,segments,scale,d.edgeResult.pointer);
    std::vector<EdgeResult> out;d.edgeResult.download(out,count,d.transfer);d.transfer.finish();return out;
}
struct HarmonicPointMotion::Implementation {
    int count,blocks,maximumIterations,width=1;double tolerance;bool externalGeometryUsed=false;
    Array<int> remaining;
    cudaStream_t stream=nullptr;PinnedTransferQueue transfer;
    Array<Point> points,boundary,displacement,residual,direction,product,result;Array<int> offsets,neighbours,preErrors,errors;Array<unsigned char> fixed;Array<PointSlide> slide;
    Array<double> weights,total,partial,wallStiffness;Array<MotionControl> control;Array<HarmonicDeviceStatus> status;
    Implementation(int n,double tol,int limit):count(n),
        blocks(cooperativeBlocks(solveMotion,std::max(1,(n+workPlan().reductionBlockThreads-1)/workPlan().reductionBlockThreads),workPlan().reductionBlockThreads,motionSharedBytes(workPlan().reductionBlockThreads))),
        maximumIterations(limit),tolerance(tol){
        checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));transfer.bind(stream);}
    ~Implementation(){transfer.discard();if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}}
    void initialize(const std::vector<Point>& p,const std::vector<int>& row,const std::vector<int>& adjacent,
        const std::vector<unsigned char>& mask,const std::vector<PointSlide>& constraints,const std::vector<double>& stiffness,
        int columns=1){
        if(!stiffness.empty()&&stiffness.size()!=p.size())throw std::invalid_argument("wall stiffness shape mismatch");
        if(mask.size()!=p.size()||row.size()!=p.size()+1||row.front()!=0||std::size_t(row.back())!=adjacent.size())
            throw std::invalid_argument("harmonic motion CSR shape mismatch");
        if(!constraints.empty()&&constraints.size()!=p.size())throw std::invalid_argument("harmonic motion slide shape mismatch");
        if(columns>1&&count){
            const int threads=workPlan().reductionBlockThreads;
            const int resident=cooperativeBlocks(solveSweepMotionBatch,INT_MAX,threads,motionSharedBytes(threads));
            constexpr int rowsPerThread=8;
            const int full=1+(count-1)/threads;
            const int balanced=std::max(1+(full-1)/rowsPerThread,resident/columns);
            const int capacity=std::min({columns,INT_MAX/count,65535});
            const int batch=std::min(capacity,resident/balanced);
            width=std::max(1,std::min(capacity,resident/blocks));
            if(batch>width){blocks=balanced;width=batch;}
        }
        PinnedTransferQueue::Operation operation(transfer);
        slide.upload(constraints,transfer);wallStiffness.upload(stiffness,transfer);
        points.upload(p,transfer);offsets.upload(row,transfer);neighbours.upload(adjacent,transfer);fixed.upload(mask,transfer);
        if(columns==1)boundary.reserve(count);
        if(width>1)remaining.reserve(1);
        for(auto* array:{&displacement,&residual,&direction,&product})array->reserve(count*width);
        result.reserve(count);preErrors.reserve(count);errors.reserve(count*width);
        total.reserve(std::size_t(count)*2);weights.reserve(adjacent.size());partial.reserve(std::size_t(4)*blocks*width);
        control.reserve(width);status.reserve(1);
        if(count)weightsKernel<<<(count+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,stream>>>(count,points.pointer,offsets.pointer,neighbours.pointer,fixed.pointer,slide.pointer,weights.pointer,total.pointer,preErrors.pointer,wallStiffness.pointer);
        transfer.finish();

    }

    HarmonicDeviceView batchModes(const HarmonicSweepDeviceProblem* input,const HarmonicSweepStatus* state,
        const Point* old,int first,cudaStream_t s){
        SweepMotionBatch batch{input,state,remaining.pointer,first,width};
        const int threads=workPlan().reductionBlockThreads,n=(count-1)/threads+1;
        prepareSweepMotionBatch<<<dim3(n,width),threads,0,s>>>(count,batch,preErrors.pointer,fixed.pointer,
            displacement.pointer,errors.pointer,control.pointer,maximumIterations);
        checked(cudaGetLastError());
        void* arguments[]={&count,&offsets.pointer,&neighbours.pointer,&weights.pointer,&total.pointer,
            &fixed.pointer,&slide.pointer,&displacement.pointer,&residual.pointer,&direction.pointer,&product.pointer,&partial.pointer,&errors.pointer,&control.pointer,&batch};
        checked(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(solveSweepMotionBatch),dim3(blocks,width),threads,
            arguments,motionSharedBytes(threads),s));
        publishSweepMotion<<<n,threads,0,s>>>(count,batch,fixed.pointer,displacement.pointer,control.pointer,errors.pointer,
            old,result.pointer,status.pointer);
        checked(cudaGetLastError());
        return {result.pointer,status.pointer};
    }
    HarmonicDeviceView enqueue(const Point* inputPoints,const Point* inputBoundary,
        const double* inputTolerance,bool represented,
        cudaStream_t callerStream,bool refreshWeights,Point* destination=nullptr){
        if(!destination)destination=result.pointer;
        if(refreshWeights&&count){
            weightsKernel<<<(count+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,callerStream>>>(count,inputPoints,offsets.pointer,
                neighbours.pointer,fixed.pointer,slide.pointer,weights.pointer,total.pointer,preErrors.pointer,wallStiffness.pointer);
            checked(cudaGetLastError());
        }
        initializeMotion<<<std::max(1,(count+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads),workPlan().faceBlockThreads,0,callerStream>>>(count,inputBoundary,
            fixed.pointer,displacement.pointer,preErrors.pointer,errors.pointer,control.pointer,
            tolerance,maximumIterations,inputTolerance);
        checked(cudaGetLastError());
        void* arguments[]={&count,&offsets.pointer,&neighbours.pointer,&weights.pointer,&total.pointer,
            &fixed.pointer,&slide.pointer,&displacement.pointer,&residual.pointer,&direction.pointer,&product.pointer,&partial.pointer,&errors.pointer,&control.pointer};
        checked(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(solveMotion),blocks,workPlan().reductionBlockThreads,arguments,motionSharedBytes(workPlan().reductionBlockThreads),callerStream));
        if(count){
            publishMotion<<<(count+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,callerStream>>>(count,inputPoints,displacement.pointer,
                inputBoundary,fixed.pointer,represented,destination,control.pointer);
            checked(cudaGetLastError());
        }
        publishMotionStatus<<<1,1,0,callerStream>>>(control.pointer,errors.pointer,status.pointer);
        checked(cudaGetLastError());
        return {destination,status.pointer};
    }
};
HarmonicPointMotion::HarmonicPointMotion(const std::vector<Point>& points,const std::vector<int>& offsets,const std::vector<int>& neighbours,
    const std::vector<unsigned char>& fixed,double tolerance,int maximumIterations,const std::vector<PointSlide>& slide,
    const std::vector<double>& wallStiffness):data_(new Implementation(points.size(),tolerance,maximumIterations)){
    data_->initialize(points,offsets,neighbours,fixed,slide,wallStiffness);
}
HarmonicPointMotion::HarmonicPointMotion(const HarmonicSweepDefinition& problem)
    :data_(new Implementation(problem.points.size(),problem.harmonicTolerance,problem.harmonicMaximumIterations)){
    data_->initialize(problem.points,problem.offsets,problem.neighbours,problem.fixed,problem.slide,{},int(problem.modes.size()));
}
HarmonicPointMotion::~HarmonicPointMotion()=default;
HarmonicDeviceView HarmonicPointMotion::solveDevice(const Point* points,const Point* boundary,
    const double* tolerance,bool represented,void* stream){
    data_->externalGeometryUsed=true;
    return data_->enqueue(points,boundary,tolerance,represented,static_cast<cudaStream_t>(stream),true);
}
void HarmonicPointMotion::prepareDeviceGeometry(const Point* points,void* rawStream){
    auto& d=*data_;d.externalGeometryUsed=true;const auto stream=static_cast<cudaStream_t>(rawStream);
    if(d.count)weightsKernel<<<(d.count-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,stream>>>(d.count,points,d.offsets.pointer,
        d.neighbours.pointer,d.fixed.pointer,d.slide.pointer,d.weights.pointer,d.total.pointer,d.preErrors.pointer,d.wallStiffness.pointer);
    checked(cudaGetLastError());
}
HarmonicDeviceView HarmonicPointMotion::solvePreparedDevice(const Point* points,const Point* boundary,
    const double* tolerance,bool represented,void* stream){
    return data_->enqueue(points,boundary,tolerance,represented,static_cast<cudaStream_t>(stream),false);
}
HarmonicDeviceView HarmonicPointMotion::deviceView()const{return {data_->result.pointer,data_->status.pointer};}
const Point* HarmonicPointMotion::initialPoints()const{return data_->points.pointer;}
const unsigned char* HarmonicPointMotion::fixedPoints()const{return data_->fixed.pointer;}
HarmonicDeviceView HarmonicPointMotion::solveSelectedDevice(const HarmonicMotionDeviceInput* input,bool represented,void* rawStream){
    auto& d=*data_;d.externalGeometryUsed=true;const auto stream=static_cast<cudaStream_t>(rawStream);
    DeviceValue<const Point*> points{&input->points},boundary{&input->boundary};
    DeviceValue<const double*> tolerance{&input->tolerance};
    if(d.count)weightsKernel<<<(d.count-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,stream>>>(d.count,points,d.offsets.pointer,d.neighbours.pointer,
        d.fixed.pointer,d.slide.pointer,d.weights.pointer,d.total.pointer,d.preErrors.pointer,d.wallStiffness.pointer);
    initializeMotion<<<std::max(1,(d.count+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads),workPlan().faceBlockThreads,0,stream>>>(d.count,boundary,d.fixed.pointer,
        d.displacement.pointer,d.preErrors.pointer,d.errors.pointer,d.control.pointer,d.tolerance,d.maximumIterations,tolerance);
    void* arguments[]={&d.count,&d.offsets.pointer,&d.neighbours.pointer,&d.weights.pointer,&d.total.pointer,
        &d.fixed.pointer,&d.slide.pointer,&d.displacement.pointer,&d.residual.pointer,&d.direction.pointer,&d.product.pointer,&d.partial.pointer,&d.errors.pointer,&d.control.pointer};
    checked(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(solveMotion),d.blocks,workPlan().reductionBlockThreads,arguments,motionSharedBytes(workPlan().reductionBlockThreads),stream));
    if(d.count)publishMotion<<<(d.count-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,stream>>>(d.count,points,d.displacement.pointer,boundary,
        d.fixed.pointer,represented,d.result.pointer,d.control.pointer);
    publishMotionStatus<<<1,1,0,stream>>>(d.control.pointer,d.errors.pointer,d.status.pointer);checked(cudaGetLastError());return deviceView();
}
HarmonicResult HarmonicPointMotion::solve(const std::vector<Point>& boundary,bool represented){
    auto& d=*data_;if(boundary.size()!=std::size_t(d.count))throw std::invalid_argument("harmonic motion boundary shape mismatch");
    PinnedTransferQueue::Operation operation(d.transfer);d.boundary.upload(boundary,d.transfer);
    const auto device=d.enqueue(d.points.pointer,d.boundary.pointer,nullptr,represented,d.stream,d.externalGeometryUsed);
    HarmonicDeviceStatus status;HarmonicResult result;
    d.transfer.download(&status,device.status,sizeof(status));
    d.result.download(result.points,d.count,d.transfer);d.transfer.finish();
    result.residual=status.residual;result.iterations=status.iterations;
    result.errorPoint=status.errorPoint;result.errorKind=status.errorKind;
    if(status.errorPoint>=0)result.points.clear();
    return result;
}

namespace {
using QrControl=MinimumNormDeviceStatus;
__host__ __device__ bool qrParallelRows(int rows,int columns){
    return columns>0&&rows/2>=columns;
}

constexpr int qrLaneColumns=16;
__host__ __device__ bool qrWarpRows(int rows,int columns){
    return columns>=32&&rows>=32;
}

__device__ bool qrColumnMajor(int rows,int columns){
    return qrParallelRows(rows,columns)&&!qrWarpRows(rows,columns);
}

struct QrLayout {
    std::size_t rowStride,columnStride;
    __device__ std::size_t index(int i,int j)const{
        return i*rowStride+j*columnStride;
    }
};
template<bool Resident>
__device__ QrLayout qrLayout(int rows,int columns){
    if(Resident&&qrColumnMajor(rows,columns))return {1,std::size_t(rows)};
    return {std::size_t(columns),1};
}
__device__ double qrDot(const double* a,const double* b,int columns,std::size_t step){
    double sum=0;
    for(int j=0;j<columns;++j)sum+=a[j*step]*b[j*step];
    return sum;
}

// Preserve the ascending column sum for each projection and norm, including
// both reorthogonalization passes. Only independent updates share lanes.
template<bool Team>
__device__ void updateQrRows(int nr,int nc,QrLayout layout,double* matrix,
    const int* order,double* rhs,double* norm,int rank,double& sharedProjection){
    const int lane=Team?int(threadIdx.x):0,lanes=Team?int(blockDim.x):1;
    const auto worker=Team?blockIdx.x:blockIdx.x*blockDim.x+threadIdx.x;
    const auto workers=Team?gridDim.x:gridDim.x*blockDim.x;
    const std::size_t step=Team?1:layout.columnStride;
    const double* pivot=matrix+layout.index(order[rank],0);
    const double pivotRhs=rhs[rank];
    for(std::size_t i=std::size_t(rank)+1+worker;i<std::size_t(nr);i+=workers){
        double* row=matrix+layout.index(order[i],0);
        double projection=0;
        if(!lane)projection=qrDot(row,pivot,nc,step);
        for(int pass=0;pass<2;++pass){
            if constexpr(Team){
                if(!lane)sharedProjection=projection;
                __syncthreads();projection=sharedProjection;
            }
            double dot=0;
            for(int j=lane;j<nc;j+=lanes){
                const auto col=j*step;
                const double x=pivot[col],v=row[col]-projection*x;
                row[col]=v;
                if constexpr(!Team)dot+=v*(pass?v:x);
            }
            if(!lane)rhs[i]-=projection*pivotRhs;
            if constexpr(Team){
                __syncthreads();
                if(!lane)projection=qrDot(row,pass?row:pivot,nc,step);
            }else projection=dot;
        }
        if(!lane)norm[i]=projection;
        if constexpr(Team)__syncthreads();
    }
}
template<int Items>
__device__ __forceinline__ void projectQrWarps(int nr,int nc,double* matrix,
    const int* order,double* rhs,double* norm,int rank,const int* deferred){
    const int lane=threadIdx.x&31;
    const int worker=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int workers=gridDim.x*(blockDim.x/32);
    const double* pivot=matrix+std::size_t(order[rank])*nc;
    const double pivotRhs=rhs[rank];
    for(std::size_t i=std::size_t(rank)+1+worker;i<std::size_t(nr);i+=workers){
        if(deferred&&deferred[i])continue;
        double* row=matrix+std::size_t(order[i])*nc;
        double values[Items?Items:1];
        const int count=Items?Items:1+(nc-1)/32;
        double dot=0;
        #pragma unroll (Items?Items:8)
        for(int k=0;k<count;++k){
            const int col=k*32+lane;
            if(col<nc){
                const double x=row[col];
                if constexpr(Items>0)values[k]=x;
                dot+=x*pivot[col];
            }
        }
        double right=lane?0:rhs[i];
        #pragma unroll
        for(int pass=0;pass<2;++pass){
            const double projection=fullWarpSum(dot);
            right-=projection*pivotRhs;
            dot=0;
            #pragma unroll (Items?Items:8)
            for(int k=0;k<count;++k){
                const int col=k*32+lane;
                if(col<nc){
                    const double x=pivot[col];
                    const double v=(Items?values[k]:row[col])-projection*x;
                    if constexpr(Items>0)values[k]=v;
                    else row[col]=v;
                    dot+=v*(pass?v:x);
                }
            }
        }
        if constexpr(Items>0){
            #pragma unroll
            for(int k=0;k<Items;++k)if(k*32+lane<nc)row[k*32+lane]=values[k];
        }
        const double length=fullWarpSum(dot);
        if(!lane){rhs[i]=right;norm[i]=length;}
    }
}
template<bool Resident,class Rows,class Columns>
__global__ void qrNorms(Rows rows,Columns columns,const double* matrix,double* norm,int* order,int* invalid){
    const int nr=rows,nc=columns;const auto layout=qrLayout<Resident>(nr,nc);
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=nr)return;
    order[i]=i;invalid[i]=0;double sum=0;
    for(int j=0;j<nc;++j){const double x=matrix[layout.index(i,j)];
        if(!isfinite(x)){invalid[i]=1;break;}sum+=x*x;}
    norm[i]=sum;if(!isfinite(sum))invalid[i]=1;
}
// The serial scan keeps rank when norm[rank] is NaN and takes the first
// row on equal norms. Seed every lane with rank and merge with that tie rule.
__device__ int qrPivotRow(int rank,int rows,const double* norm,int* warpWinner){
    const int lane=threadIdx.x%warpSize;
    int row=rank;
    double value=norm[rank];
    for(std::size_t i=std::size_t(rank)+1+threadIdx.x;i<std::size_t(rows);i+=blockDim.x){
        const double candidate=norm[i];
        if(candidate>value){value=candidate;row=int(i);}
    }
    const int warpLanes=min(warpSize,int(blockDim.x-threadIdx.x+lane));
    const unsigned mask=0xffffffffu>>(warpSize-warpLanes);
    for(int shift=warpSize/2;shift>0;shift/=2){
        const double otherValue=__shfl_down_sync(mask,value,shift);
        const int otherRow=__shfl_down_sync(mask,row,shift);
        if(lane+shift<warpLanes
            &&(otherValue>value||(otherValue==value&&otherRow<row))){
            value=otherValue;row=otherRow;
        }
    }
    if(!lane)warpWinner[threadIdx.x/warpSize]=row;
    __syncthreads();
    if(!threadIdx.x){
        for(int w=1;w<int((blockDim.x+warpSize-1)/warpSize);++w){
            const int otherRow=warpWinner[w];
            const double otherValue=norm[otherRow];
            if(otherValue>value||(otherValue==value&&otherRow<row)){value=otherValue;row=otherRow;}
        }
    }
    return row;
}
template<class Rows,class Columns>
__global__ void qrInitialize(Rows rows,Columns columns,const double* norm,const int* invalid,QrControl* c){
    const int nr=rows,nc=columns;
    __shared__ int warpWinner[32];
    bool bad=false;
    for(int i=threadIdx.x;i<nr;i+=blockDim.x)bad|=invalid[i]!=0;
    const int error=__syncthreads_or(bad);
    if(error||!nr){
        if(!threadIdx.x){
            *c={};
            for(int i=0;i<nr;++i){
                if(invalid[i]){c->error=1;return;}
                c->largest=fmax(c->largest,sqrt(norm[i]));
            }
        }
        return;
    }
    const int row=qrPivotRow(0,nr,norm,warpWinner);
    if(!threadIdx.x){*c={};c->largest=sqrt(norm[row]);c->active=nc>0;}
}
__device__ inline void finishDeferredQrRows(int nr,int nc,const int* deferred,const int* order,
    const double* matrix,const double* delta,double* rhs,int rank){
    const int lane=threadIdx.x&31;
    const int worker=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    const int workers=gridDim.x*(blockDim.x/32);
    for(std::size_t i=std::size_t(rank)+worker;i<std::size_t(nr);i+=workers){
        if(!deferred[i])continue;
        const int row=order[i];
        const double* a=matrix+std::size_t(row)*nc;
        double dot=0;
        for(int j=lane;j<nc;j+=32)dot+=a[j]*delta[j];
        const double change=fullWarpSum(dot);
        if(!lane)rhs[i]-=change;
    }
}
template<bool Resident,class Rows,class Columns,class Tolerance>
__global__ void solveQr(Rows rows,Columns columns,Tolerance rankTolerance,double* matrix,double* norm,int* order,double* rhs,double* delta,QrControl* c,int* flags){
    const int nr=rows,nc=columns;const double tolerance=rankTolerance;
    const auto layout=qrLayout<Resident>(nr,nc);
    __shared__ double projection;
    __shared__ int warpWinner[32];
    auto grid=cooperative_groups::this_grid();const int index=blockIdx.x*blockDim.x+threadIdx.x,stride=blockDim.x*gridDim.x;
    const bool warpRows=qrWarpRows(nr,nc)&&blockDim.x%32==0;
    const bool defer=warpRows&&qrParallelRows(nr,nc)&&tolerance>0&&tolerance<1;
    if(!c->active)return;
    if(defer){
        const double cutoff=(0.5*tolerance)*c->largest;
        for(std::size_t i=index;i<std::size_t(nr);i+=stride)flags[i]=norm[i]<cutoff*cutoff;
    }
    const int* deferred=defer?flags:nullptr;
    grid.sync();
    const int limit=nr<nc?nr:nc;
    for(int rank=0;rank<limit;++rank){
        if(!blockIdx.x){
            const int pivot=qrPivotRow(rank,nr,norm,warpWinner);
            if(!threadIdx.x){
                const double length=sqrt(norm[pivot]);
                if(!(length>tolerance*c->largest))c->active=0;
                else{const int p=order[rank];order[rank]=order[pivot];order[pivot]=p;
                    if(deferred){const int flag=flags[rank];flags[rank]=flags[pivot];flags[pivot]=flag;}
                    const double n=norm[rank];norm[rank]=norm[pivot];norm[pivot]=n;
                    const double r=rhs[rank];rhs[rank]=rhs[pivot];rhs[pivot]=r;
                    rhs[rank]/=length;c->length=length;
                    if(!isfinite(rhs[rank])){c->error=2;c->active=0;}
                    else c->rank=rank+1;}
            }
        }
        grid.sync();if(!c->active)break;
        for(int j=index;j<nc;j+=stride){double& x=matrix[layout.index(order[rank],j)];x/=c->length;delta[j]+=x*rhs[rank];}
        grid.sync();
        if(warpRows)
        {
            if(nc<=32*4)projectQrWarps<4>(nr,nc,matrix,order,rhs,norm,rank,deferred);
            else if(nc<=32*8)projectQrWarps<8>(nr,nc,matrix,order,rhs,norm,rank,deferred);
            else if(nc<=32*12)projectQrWarps<12>(nr,nc,matrix,order,rhs,norm,rank,deferred);
            else if(nc<=32*qrLaneColumns)projectQrWarps<qrLaneColumns>(nr,nc,matrix,order,rhs,norm,rank,deferred);
            else projectQrWarps<0>(nr,nc,matrix,order,rhs,norm,rank,deferred);
        }
        else if(qrParallelRows(nr,nc))updateQrRows<false>(nr,nc,layout,matrix,order,rhs,norm,rank,projection);
        else updateQrRows<true>(nr,nc,layout,matrix,order,rhs,norm,rank,projection);
        grid.sync();
    }
    if(!index&&c->rank==limit)c->active=0;
    if(deferred&&c->rank)finishDeferredQrRows(nr,nc,deferred,order,matrix,delta,rhs,c->rank);
}

}

namespace {
__global__ void prepareQrProblem(const MinimumNormDeviceProblem* input,int rows,int columns,
    MinimumNormDeviceProblem* operation,int* invalid){
    auto problem=*input;
    *invalid=problem.rows<0||problem.rows>rows||problem.columns<0||problem.columns>columns
        ||(problem.rows&&problem.columns&&!problem.matrix)||(problem.rows&&!problem.rhs);
    if(*invalid){problem.rows=problem.columns=0;}
    *operation=problem;
}
__global__ void copyQrProblem(const MinimumNormDeviceProblem* operation,double* matrix,double* rhs,double* delta){
    const auto problem=*operation;const std::size_t entries=std::size_t(problem.rows)*problem.columns;
    const auto index=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x,stride=std::size_t(blockDim.x)*gridDim.x;
    if(problem.matrix!=matrix){
        if(qrColumnMajor(problem.rows,problem.columns)){
            const auto layout=qrLayout<true>(problem.rows,problem.columns);
            for(std::size_t i=index;i<entries;i+=stride){
                const int row=int(i/problem.columns),column=int(i%problem.columns);
                matrix[layout.index(row,column)]=problem.matrix[i];
            }
        }else for(std::size_t i=index;i<entries;i+=stride)matrix[i]=problem.matrix[i];
    }
    for(std::size_t i=index;i<std::size_t(problem.rows);i+=stride)rhs[i]=problem.rhs[i];
    for(std::size_t i=index;i<std::size_t(problem.columns);i+=stride)delta[i]=0;
}
__global__ void qrShapeStatus(const int* invalid,QrControl* control){if(*invalid){control->error=1;control->active=0;}}
}
struct ResidentDenseMinimumNorm::Implementation {
    int rows=0,columns=0,blocks=1,threads=workPlan().sparseBlockThreads;
    Array<double> matrix,rhs,norm,delta;Array<int> order,invalid,shapeInvalid;
    Array<QrControl> control;Array<MinimumNormDeviceProblem> operation;
    Implementation(int nr,int nc):rows(nr),columns(nc){
        if(nr<0||nc<0||(nc&&std::size_t(nr)>std::numeric_limits<std::size_t>::max()/sizeof(double)/std::size_t(nc)))
            throw std::invalid_argument("resident minimum-norm capacity is not representable");
        fitWorkBlock("gpuSparseBlockThreads",threads,solveQr<true,DeviceValue<int>,DeviceValue<int>,DeviceValue<double>>);
        const int rowBlocks=1+(std::max(1,nr)-1)/threads;
        const int teamBlocks=nc?int(std::min<std::int64_t>(nr,2LL*nc-1)):0;
        const int groups=qrWarpRows(nr,nc)&&threads%32==0
            ?1+(nr-1)/(threads/32):std::max(rowBlocks,teamBlocks);
        blocks=cooperativeBlocks(solveQr<true,DeviceValue<int>,DeviceValue<int>,DeviceValue<double>>,
            groups,threads);
        matrix.reserve(std::size_t(nr)*nc);rhs.reserve(nr);norm.reserve(nr);delta.reserve(nc);
        order.reserve(nr);invalid.reserve(nr);control.reserve(1);shapeInvalid.reserve(1);operation.reserve(1);
    }
};
ResidentDenseMinimumNorm::ResidentDenseMinimumNorm(int nr,int nc):data_(new Implementation(nr,nc)){}
ResidentDenseMinimumNorm::~ResidentDenseMinimumNorm()=default;
double* ResidentDenseMinimumNorm::assemblyMatrix()const{return data_->matrix.pointer;}
MinimumNormDeviceView ResidentDenseMinimumNorm::view()const{
    const auto& d=*data_;return {d.delta.pointer,d.rhs.pointer,d.control.pointer,d.matrix.pointer,d.order.pointer};
}
void ResidentDenseMinimumNorm::solve(const MinimumNormDeviceProblem* input,void* rawStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(rawStream);
    prepareQrProblem<<<1,1,0,stream>>>(input,d.rows,d.columns,d.operation.pointer,d.shapeInvalid.pointer);
    copyQrProblem<<<d.blocks,d.threads,0,stream>>>(d.operation.pointer,d.matrix.pointer,d.rhs.pointer,d.delta.pointer);
    DeviceValue<int> nr{&d.operation.pointer->rows},nc{&d.operation.pointer->columns};
    DeviceValue<double> tolerance{&d.operation.pointer->rankTolerance};
    if(d.rows)qrNorms<true><<<(d.rows-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,stream>>>(nr,nc,d.matrix.pointer,d.norm.pointer,d.order.pointer,d.invalid.pointer);
    qrInitialize<<<1,d.threads,0,stream>>>(nr,nc,d.norm.pointer,d.invalid.pointer,d.control.pointer);
    qrShapeStatus<<<1,1,0,stream>>>(d.shapeInvalid.pointer,d.control.pointer);
    void* arguments[]={&nr,&nc,&tolerance,&d.matrix.pointer,&d.norm.pointer,&d.order.pointer,&d.rhs.pointer,&d.delta.pointer,&d.control.pointer,&d.invalid.pointer};
    checked(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(solveQr<true,DeviceValue<int>,DeviceValue<int>,DeviceValue<double>>),d.blocks,d.threads,arguments,0,stream));
    checked(cudaGetLastError());
}
namespace {
template<class Input>
__global__ void planarValues(int count,Input input,Polynomial* out){
    const SweepLinearizationDeviceInput p=input;if(!p.active)return;
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(p.planarCount< -1||p.planarCount>count)return;
    if(p.planarCount>=0)count=p.planarCount;
    if(i<count)out[i]=planarPolynomial(p.old,p.endpoint,p.planar[i]);
}
__device__ inline void linearizeSweepRow(int i,int faceCount,int planarCount,TopologyView t,
    const SweepLinearizationDeviceInput& p,const int* faces,double* out,std::size_t stride){
    if(i<faceCount)out[i*stride]=sweepDerivative(t,p.old,p.endpoint,p.mode,faces[i])/p.scales[i];
    else if(i<faceCount+(p.planarCount<0?planarCount:p.planarCount)){const int j=i-faceCount;if(j>=planarCount)return;const auto plane=p.planar[j];
        const auto polynomial=planarPolynomial(p.old,p.endpoint,plane,p.mode);
        for(int k=0;k<3;++k)out[(faceCount+3*j+k)*stride]=polynomial.value[k]/plane.scale;}
}
template<class Input>
__global__ void linearizationColumn(int faceCount,int planarCount,TopologyView t,Input input,
    const int* faces,double* out){
    const SweepLinearizationDeviceInput p=input;if(!p.active||p.planarCount< -1||p.planarCount>planarCount)return;
    linearizeSweepRow(blockIdx.x*blockDim.x+threadIdx.x,faceCount,planarCount,t,p,faces,out,1);
}
template<class Input>
__global__ void accumulateMode(int count,Input input,Point* correction){
    const SweepLinearizationDeviceInput q=input;if(!q.active)return;
    const int p=blockIdx.x*blockDim.x+threadIdx.x;if(p<count)correction[p]+=q.mode[p]*q.coefficient;
}
__global__ void resetModeCorrection(int count,Point* correction){
    const int p=blockIdx.x*blockDim.x+threadIdx.x;if(p<count)correction[p]={};
}
}
struct ResidentSweepLinearization::Implementation {
    int points=0,faceCount=0,planarCount=0;
    Array<int> offsets,indices,faces;Array<double> column;
    Array<Point> correction;Array<Polynomial> polynomials;
    TopologyView view()const{return {offsets.pointer,indices.pointer,nullptr,nullptr,nullptr,nullptr,nullptr};}
};
ResidentSweepLinearization::ResidentSweepLinearization(const Topology& topology,int points,
    const std::vector<int>& faces,int planarCount):data_(new Implementation){
    if(points<0||planarCount<0||faces.size()>std::size_t(INT_MAX)
        ||std::size_t(planarCount)>(std::size_t(INT_MAX)-faces.size())/3)
        throw std::invalid_argument("resident sweep linearization shape is not representable");
    auto& d=*data_;d.points=points;d.faceCount=faces.size();d.planarCount=planarCount;
    PinnedTransferQueue transfer;PinnedTransferQueue::Operation operation(transfer);
    d.offsets.upload(topology.faceOffsets,transfer);d.indices.upload(topology.facePoints,transfer);
    d.faces.upload(faces,transfer);d.column.reserve(std::size_t(d.faceCount)+3*std::size_t(planarCount));
    d.correction.reserve(points);d.polynomials.reserve(planarCount);transfer.finish();
}
ResidentSweepLinearization::~ResidentSweepLinearization()=default;
Point* ResidentSweepLinearization::correctionStorage()const{return data_->correction.pointer;}
SweepLinearizationDeviceView ResidentSweepLinearization::view()const{
    const auto& d=*data_;return {d.polynomials.pointer,d.column.pointer,d.correction.pointer};
}
void ResidentSweepLinearization::planarity(const SweepLinearizationDeviceInput* input,void* rawStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(rawStream);
    if(d.planarCount)planarValues<<<(d.planarCount-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,stream>>>(d.planarCount,
        DeviceValue<SweepLinearizationDeviceInput>{input},d.polynomials.pointer);
    checked(cudaGetLastError());
}
void ResidentSweepLinearization::column(const SweepLinearizationDeviceInput* input,void* rawStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(rawStream);const int work=d.faceCount+d.planarCount;
    if(work)linearizationColumn<<<(work-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,stream>>>(d.faceCount,d.planarCount,d.view(),
        DeviceValue<SweepLinearizationDeviceInput>{input},d.faces.pointer,d.column.pointer);
    checked(cudaGetLastError());
}
void ResidentSweepLinearization::resetCorrection(void* rawStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(rawStream);
    if(d.points)resetModeCorrection<<<(d.points-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,stream>>>(d.points,d.correction.pointer);
    checked(cudaGetLastError());
}
void ResidentSweepLinearization::accumulate(const SweepLinearizationDeviceInput* input,void* rawStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(rawStream);
    if(d.points)accumulateMode<<<(d.points-1)/workPlan().faceBlockThreads+1,workPlan().faceBlockThreads,0,stream>>>(d.points,
        DeviceValue<SweepLinearizationDeviceInput>{input},d.correction.pointer);
    checked(cudaGetLastError());
}

struct SweepLinearization::Implementation {
    cudaStream_t stream=nullptr;PinnedTransferQueue transfer;int points=0,faceCount=0,planarCount=0;
    Array<int> offsets,indices,faces;Array<double> scales,column;Array<PlanarConstraint> planar;
    Array<Point> old,end,mode,correction;Array<Polynomial> polynomials;
    Implementation(){checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));transfer.bind(stream);}
    ~Implementation(){transfer.discard();if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}}
    TopologyView view()const{return {offsets.pointer,indices.pointer,nullptr,nullptr,nullptr,nullptr,nullptr};}
};
SweepLinearization::SweepLinearization(const Topology& t,const std::vector<Point>& old,const std::vector<int>& faces,
    const std::vector<double>& scales,const std::vector<PlanarConstraint>& planar):data_(new Implementation){
    if(faces.size()!=scales.size())throw std::invalid_argument("sweep face scale shape mismatch");
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfer);d.points=old.size();d.faceCount=faces.size();d.planarCount=planar.size();
    d.offsets.upload(t.faceOffsets,d.transfer);d.indices.upload(t.facePoints,d.transfer);d.old.upload(old,d.transfer);
    d.faces.upload(faces,d.transfer);d.scales.upload(scales,d.transfer);d.planar.upload(planar,d.transfer);
    for(auto* array:{&d.end,&d.mode,&d.correction})array->reserve(d.points);
    d.column.reserve(std::size_t(d.faceCount)+3*std::size_t(d.planarCount));d.polynomials.reserve(d.planarCount);d.transfer.finish();
}
SweepLinearization::~SweepLinearization()=default;
void SweepLinearization::endpoint(const std::vector<Point>& points){
    auto& d=*data_;if(points.size()!=std::size_t(d.points))throw std::invalid_argument("sweep endpoint shape mismatch");
    PinnedTransferQueue::Operation operation(d.transfer);d.end.upload(points,d.transfer);d.transfer.finish();
}
std::vector<Polynomial> SweepLinearization::planarity(const std::vector<Point>& points){
    endpoint(points);auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfer);
    if(d.planarCount)planarValues<<<(d.planarCount+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,d.stream>>>(d.planarCount,
        SweepLinearizationDeviceInput{d.old.pointer,d.end.pointer,nullptr,nullptr,d.planar.pointer,0},d.polynomials.pointer);
    std::vector<Polynomial> out;d.polynomials.download(out,d.planarCount,d.transfer);d.transfer.finish();return out;
}
std::vector<double> SweepLinearization::column(const std::vector<Point>& mode){
    auto& d=*data_;if(mode.size()!=std::size_t(d.points))throw std::invalid_argument("sweep mode shape mismatch");
    PinnedTransferQueue::Operation operation(d.transfer);d.mode.upload(mode,d.transfer);const int work=d.faceCount+d.planarCount;
    if(work)linearizationColumn<<<(work+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,d.stream>>>(d.faceCount,d.planarCount,d.view(),
        SweepLinearizationDeviceInput{d.old.pointer,d.end.pointer,d.mode.pointer,d.scales.pointer,d.planar.pointer,0},d.faces.pointer,d.column.pointer);
    std::vector<double> out;d.column.download(out,std::size_t(d.faceCount)+3*std::size_t(d.planarCount),d.transfer);d.transfer.finish();return out;
}
void SweepLinearization::resetCorrection(){auto& d=*data_;if(d.points)checked(cudaMemsetAsync(d.correction.pointer,0,std::size_t(d.points)*sizeof(Point),d.stream));}
void SweepLinearization::accumulate(const std::vector<Point>& mode,double coefficient){
    auto& d=*data_;if(mode.size()!=std::size_t(d.points))throw std::invalid_argument("sweep correction mode shape mismatch");
    PinnedTransferQueue::Operation operation(d.transfer);d.mode.upload(mode,d.transfer);
    if(d.points)accumulateMode<<<(d.points+workPlan().faceBlockThreads-1)/workPlan().faceBlockThreads,workPlan().faceBlockThreads,0,d.stream>>>(d.points,
        SweepLinearizationDeviceInput{nullptr,nullptr,d.mode.pointer,nullptr,nullptr,coefficient},d.correction.pointer);
    d.transfer.finish();
}
std::vector<Point> SweepLinearization::correction(){auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfer);
    std::vector<Point> out;d.correction.download(out,d.points,d.transfer);d.transfer.finish();return out;}
}}}

#include "HarmonicSweepCorrection.cuh"


#include "SweepTrial.cuh"
#include "SweepResidual.cuh"
#include "SweepLineSearch.cuh"

#include "InterfacePointDisplacement.cuh"

#include "InterfaceGasPointMotion.cuh"

#include "InterfaceGasStage.cuh"

#include "SweepPlanarity.cuh"

#include "LocalFrameStageGeometry.cuh"
#include "CertifiedSweepNewton.cuh"

namespace ugkp { namespace gpu {
void fitGeometryBlocks(WorkPlan& work){
    fitWorkBlock("gpuCellBlockThreads",work.cellBlockThreads,geometry::boundWallSeeds);
    fitWorkBlock("gpuReductionBlockThreads",work.reductionBlockThreads,geometry::wallDistanceKernel,sizeof(double)+sizeof(int));
    fitWorkBlock("gpuCellBlockThreads",work.cellBlockThreads,geometry::certifyTrajectory);
    fitWorkBlock("gpuFaceBlockThreads",work.faceBlockThreads,geometry::surfaceEdgesKernel);
    fitWorkBlock("gpuFaceBlockThreads",work.faceBlockThreads,geometry::surfaceEdgeMetrics);
}
}}
