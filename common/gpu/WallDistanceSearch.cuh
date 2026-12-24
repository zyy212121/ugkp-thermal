#pragma once
#include "PolyhedralGeometry.H"
#include "PolyhedralGeometryStorage.cuh"
#include "ExtendedGeometryMath.H"
#include "WorkPlan.H"
#include <cub/device/device_merge_sort.cuh>
#include <climits>
#include <limits>

namespace ugkp { namespace gpu { namespace geometry { namespace {
constexpr double maximumDistance=std::numeric_limits<double>::max();
constexpr double boxLimit=std::numeric_limits<float>::max()/8.;
constexpr int directWallCount=32;

struct alignas(16) WallBox {
    float3 lo{},hi{};
    int source=-1;
    unsigned key=0;
    __device__ int index()const{return source>=0?source:~source;}
};
struct WallOrder {
    __host__ __device__ bool operator()(const WallBox& a,const WallBox& b)const{
        return a.key==b.key?a.source<b.source:a.key<b.key;
    }
};
struct WallSearchStorage {
    Array<WallBox> tree;
    Array<unsigned char> temporary;
    std::size_t bytes=0;
    void reserve(int count){
        tree.reserve(2*std::size_t(count));
        if(count>directWallCount){
            checked(cub::DeviceMergeSort::SortKeys(nullptr,bytes,tree.pointer+count,count,WallOrder{}));
            temporary.reserve(bytes);
        }
    }
};

__device__ bool boundedPoint(Point p){
    return fabs(p.x)<=boxLimit&&fabs(p.y)<=boxLimit&&fabs(p.z)<=boxLimit;
}
__device__ float3 lowerVertex(Point p){
    return {__double2float_rd(p.x),__double2float_rd(p.y),__double2float_rd(p.z)};
}
__device__ float3 upperVertex(Point p){
    return {__double2float_ru(p.x),__double2float_ru(p.y),__double2float_ru(p.z)};
}
__global__ void wallBoxesKernel(int count,TopologyView t,const Point* points,const int* walls,
    WallBox* leaves,const int* coordinatesDiffer){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    WallBox box;
    box.source=~int(i);
    if(coordinatesDiffer&&!*coordinatesDiffer){leaves[i]=box;return;}
    const int face=walls[i],begin=t.faceOffsets[face],end=t.faceOffsets[face+1];
    if(end-begin<3){leaves[i]=box;return;}
    Point lo=points[t.facePoints[begin]],hi=lo;
    for(int j=begin;j<end;++j){
        const auto p=points[t.facePoints[j]];
        if(!boundedPoint(p)){leaves[i]=box;return;}
        lo.x=fmin(lo.x,p.x);lo.y=fmin(lo.y,p.y);lo.z=fmin(lo.z,p.z);
        hi.x=fmax(hi.x,p.x);hi.y=fmax(hi.y,p.y);hi.z=fmax(hi.z,p.z);
    }
    box.lo=lowerVertex(lo);box.hi=upperVertex(hi);box.source=int(i);
    leaves[i]=box;
}

__global__ void encloseWallChildren(unsigned begin,unsigned end,WallBox* tree,const int* coordinatesDiffer){
    const unsigned i=begin+blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=end||(coordinatesDiffer&&!*coordinatesDiffer))return;
    const auto a=tree[2*i],b=tree[2*i+1];
    WallBox parent;
    if(a.source>=0&&b.source>=0){
        parent.source=0;
        parent.lo={fminf(a.lo.x,b.lo.x),fminf(a.lo.y,b.lo.y),fminf(a.lo.z,b.lo.z)};
        parent.hi={fmaxf(a.hi.x,b.hi.x),fmaxf(a.hi.y,b.hi.y),fmaxf(a.hi.z,b.hi.z)};
    }
    tree[i]=parent;
}

__device__ unsigned spreadWallCoordinate(float low,float high,float origin,float extent){
    const float q=(.5f*(low+high)-origin)/extent;
    unsigned value=unsigned(fmaxf(0.f,fminf(1023.f,1024.f*q)));
    value=(value|(value<<16))&0x030000ffu;
    value=(value|(value<<8))&0x0300f00fu;
    value=(value|(value<<4))&0x030c30c3u;
    return (value|(value<<2))&0x09249249u;
}
__global__ void wallMortonKeys(int count,WallBox* tree,const int* coordinatesDiffer){
    const unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count||(coordinatesDiffer&&!*coordinatesDiffer))return;
    const auto domain=tree[1];
    auto& leaf=tree[unsigned(count)+i];
    const auto lo=domain.lo,hi=domain.hi;
    const float extent=fmaxf(hi.x-lo.x,fmaxf(hi.y-lo.y,hi.z-lo.z));
    if(domain.source<0||!(extent>0)){leaf.key=i;return;}
    leaf.key=spreadWallCoordinate(leaf.lo.x,leaf.hi.x,lo.x,extent)
        |(spreadWallCoordinate(leaf.lo.y,leaf.hi.y,lo.y,extent)<<1)
        |(spreadWallCoordinate(leaf.lo.z,leaf.hi.z,lo.z,extent)<<2);
}

void prepareWallBounds(int count,TopologyView topology,const Point* points,const int* walls,
    WallSearchStorage& storage,cudaStream_t stream,const int* coordinatesDiffer=nullptr){
    if(!count)return;
    auto* tree=storage.tree.pointer;
    const int threads=workPlan().faceBlockThreads;
    const int blocks=1+(count-1)/threads;
    wallBoxesKernel<<<blocks,threads,0,stream>>>(count,topology,points,walls,tree+count,coordinatesDiffer);
    checked(cudaGetLastError());
    const auto rebuild=[&](){
        for(unsigned end=count;end>1;end=(end+1)/2){
            const unsigned begin=(end+1)/2;
            encloseWallChildren<<<1+(end-begin-1)/threads,threads,0,stream>>>(begin,end,tree,coordinatesDiffer);
            checked(cudaGetLastError());
        }
    };
    rebuild();
    if(count>directWallCount){
        wallMortonKeys<<<blocks,threads,0,stream>>>(count,tree,coordinatesDiffer);
        checked(cudaGetLastError());
        checked(cub::DeviceMergeSort::SortKeys(storage.temporary.pointer,storage.bytes,tree+count,count,WallOrder{},stream));
        rebuild();
    }
}

__device__ float seedEstimate(float3 p,const WallBox& box){
    const float x=fmaxf(0.f,fmaxf(box.lo.x-p.x,p.x-box.hi.x));
    const float y=fmaxf(0.f,fmaxf(box.lo.y-p.y,p.y-box.hi.y));
    const float z=fmaxf(0.f,fmaxf(box.lo.z-p.z,p.z-box.hi.z));
    return x*x+y*y+z*z;
}

__global__ void findWallSeeds(int count,const Point* centres,unsigned wallCount,const WallBox* tree,
    WallDistanceResult* output,const int* coordinatesDiffer){
    const unsigned cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell>=count||(coordinatesDiffer&&!*coordinatesDiffer))return;
    const auto q=centres[cell];
    const float3 centre{float(q.x),float(q.y),float(q.z)};
    unsigned node=1,pending=0;
    int seed=0;
    float best=std::numeric_limits<float>::max();
    for(;;){
        if(node<wallCount){
            const float a=seedEstimate(centre,tree[2*node]),b=seedEstimate(centre,tree[2*node+1]);
            if(fminf(a,b)<best){
                pending=(pending<<1)|unsigned(fmaxf(a,b)<best);
                node=2*node+(b<a);
                continue;
            }
        }else{
            const float d=seedEstimate(centre,tree[node]);
            if(d<best){best=d;seed=tree[node].index();}
        }
        if(!pending)break;
        const int climb=__ffs(pending)-1;
        node=(node>>climb)^1u;
        pending=(pending>>climb)&~1u;
    }
    output[cell].invalidFace=seed;
}

struct WallRadius {
    float3 lo,hi;
    float squared;
    bool bounded;
    __device__ explicit WallRadius(Point p,double distance)
        :lo(lowerVertex(p)),hi(upperVertex(p)),bounded(boundedPoint(p)){set(distance);}
    __device__ void set(double distance){
        const float r=__double2float_ru(nextafter(distance,maximumDistance));
        squared=__fmul_ru(r,r);
    }
    __device__ bool excludes(const WallBox& b)const{
        if(!bounded||b.source<0)return false;
        const float x=fmaxf(0.f,fmaxf(__fsub_rd(b.lo.x,hi.x),__fsub_rd(lo.x,b.hi.x)));
        const float y=fmaxf(0.f,fmaxf(__fsub_rd(b.lo.y,hi.y),__fsub_rd(lo.y,b.hi.y)));
        const float z=fmaxf(0.f,fmaxf(__fsub_rd(b.lo.z,hi.z),__fsub_rd(lo.z,b.hi.z)));
        return __fmaf_rd(x,x,__fmaf_rd(y,y,__fmul_rd(z,z)))>squared;
    }
};


__device__ double separationLower(Point p,Point v,Point d){
    const double x=d.x>=0?__dsub_rd(p.x,v.x):__dsub_ru(p.x,v.x);
    const double y=d.y>=0?__dsub_rd(p.y,v.y):__dsub_ru(p.y,v.y);
    const double z=d.z>=0?__dsub_rd(p.z,v.z):__dsub_ru(p.z,v.z);
    return __fma_rd(d.x,x,__fma_rd(d.y,y,__dmul_rd(d.z,z)));
}
__device__ bool separatedFromTriangle(Point p,Point a,Point b,Point c,Point d,double best){
    if(!finite(d)||!finite(a)||!finite(b)||!finite(c)||!finite(p))return false;
    const double x=separationLower(p,a,d),y=separationLower(p,b,d),z=separationLower(p,c,d);
    if(!(x>0&&y>0&&z>0))return false;
    const double projection=fmin(x,fmin(y,z));
    const double norm2=__fma_ru(d.x,d.x,__fma_ru(d.y,d.y,__dmul_ru(d.z,d.z)));
    const double guard=nextafter(best,maximumDistance);
    return __dmul_rd(projection,projection)>__dmul_ru(__dmul_ru(guard,guard),norm2);
}
__device__ float3 wallDirection(Point d){return {float(d.x),float(d.y),float(d.z)};}
__device__ float wallDot(float3 a,float3 b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ bool wallTriangleBeyond(Point p,Point a,Point b,Point c,double best){
    if(!(best<maximumDistance))return false;
    const auto u=wallDirection(b-a),v=wallDirection(c-a);
    const auto x=wallDirection(p-a),y=wallDirection(p-b),z=wallDirection(p-c);
    const auto w=closestTriangleWeights(wallDot(u,x),wallDot(v,x),wallDot(u,y),wallDot(v,y),wallDot(u,z),wallDot(v,z));
    const Point axis{x.x-w.b*u.x-w.c*v.x,x.y-w.b*u.y-w.c*v.y,x.z-w.b*u.z-w.c*v.z};
    return separatedFromTriangle(p,a,b,c,axis,best);
}

__global__ void boundWallSeeds(int count,TopologyView t,const Point* points,const Point* centres,
    const int* walls,WallDistanceResult* output,const int* coordinatesDiffer){
    const unsigned cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell>=count||(coordinatesDiffer&&!*coordinatesDiffer))return;
    const int seed=output[cell].invalidFace;
    const int face=walls[seed],begin=t.faceOffsets[face],end=t.faceOffsets[face+1];
    const Point centre=centres[cell];
    double upper=maximumDistance;
    bool invalid=false;
    for(int j=begin+1;j+1<end;++j){
        const auto a=points[t.facePoints[begin]],b=points[t.facePoints[j]],c=points[t.facePoints[j+1]];
        if(wallTriangleBeyond(centre,a,b,c,upper))continue;
        const double q=extended::triangleDistance(centre,a,b,c);
        if(!std::isfinite(q))invalid=true;
        else if(q<upper)upper=q;
    }
    output[cell]={upper,invalid?~seed:seed};
}

__device__ unsigned afterWallSubtree(unsigned node){
    const unsigned sibling=(node>>(__ffs(~node)-1))+1;
    return sibling==1?0:sibling;
}

__global__ void wallDistanceKernel(int count,TopologyView t,const Point* points,const Point* centres,
    unsigned wallCount,const int* walls,const WallBox* tree,WallDistanceResult* output,CoincidentWallDistance reuse){
    const unsigned cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell>=count)return;
    if(reuse.coordinatesDiffer&&!*reuse.coordinatesDiffer){output[cell]=reuse.previous[cell];return;}
    const Point centre=centres[cell];
    const int prepared=output[cell].invalidFace;
    const int seed=prepared<0?~prepared:prepared;
    int invalid=prepared<0?seed:INT_MAX;
    double best=output[cell].distance;
    WallRadius radius(centre,best);
    unsigned node=1;
    int begin=0,end=0,next=0,source=0;
    for(;;){
        int triangle=-1;
        while(triangle<0&&(node||next+1<end)){
            if(next+1>=end){
                const WallBox box=tree[node];
                if(!radius.excludes(box)){
                    if(node<wallCount){node*=2;continue;}
                    source=box.index();
                    if(source!=seed){
                        const int f=walls[source];
                        begin=t.faceOffsets[f];end=t.faceOffsets[f+1];next=begin+1;
                    }
                }
                node=afterWallSubtree(node);
            }else{
                const auto a=points[t.facePoints[begin]],b=points[t.facePoints[next]],c=points[t.facePoints[next+1]];
                if(!wallTriangleBeyond(centre,a,b,c,best))triangle=next;
                ++next;
            }
        }
        if(triangle<0)break;
        const double d=extended::triangleDistance(centre,points[t.facePoints[begin]],
            points[t.facePoints[triangle]],points[t.facePoints[triangle+1]]);
        if(!std::isfinite(d)){invalid=min(invalid,source);continue;}
        if(d<best){best=d;radius.set(best);}
    }
    output[cell]={best,invalid==INT_MAX?-1:walls[invalid]};
}

__global__ void emptyWallDistances(int count,WallDistanceResult* output,CoincidentWallDistance reuse){
    const unsigned cell=blockIdx.x*blockDim.x+threadIdx.x;
    if(cell<count)output[cell]=(reuse.coordinatesDiffer&&!*reuse.coordinatesDiffer)
        ?reuse.previous[cell]:WallDistanceResult{};
}
void evaluateWallDistances(int count,TopologyView t,const Point* points,const Point* centres,int wallCount,
    const int* walls,const WallBox* tree,WallDistanceResult* output,cudaStream_t stream,CoincidentWallDistance reuse={}){
    if(!count)return;
    const int width=workPlan().cellBlockThreads,reduce=workPlan().reductionBlockThreads;
    const int blocks=1+(count-1)/width;
    if(!wallCount){
        emptyWallDistances<<<blocks,width,0,stream>>>(count,output,reuse);
        checked(cudaGetLastError());
        return;
    }
    findWallSeeds<<<blocks,width,0,stream>>>(count,centres,wallCount,tree,output,reuse.coordinatesDiffer);
    checked(cudaGetLastError());
    boundWallSeeds<<<blocks,width,0,stream>>>(count,t,points,centres,walls,output,reuse.coordinatesDiffer);
    checked(cudaGetLastError());
    wallDistanceKernel<<<1+(count-1)/reduce,reduce,0,stream>>>(count,t,points,centres,
        wallCount,walls,tree,output,reuse);
    checked(cudaGetLastError());
}
}}}}
