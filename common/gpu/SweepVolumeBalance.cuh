// A retained straight-line trajectory sweeps V(t)=a*t+b*t^2+c*t^3.
// Reparameterizing it preserves fixed points, linear slide constraints, and
// harmonic interior motion. The caller certifies both meshes at the new end.
namespace {
struct VolumeCurve {double a,b,c;};
__global__ void sumVolumeCurve(TopologyView mesh,const int* faces,int count,const Point* old,
    const Point* end,const int* group,VolumeCurve* curves){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    VolumeCurve sum{};
    int body=0;
    if(i<count){
        const int f=faces[i],lo=mesh.faceOffsets[f],hi=mesh.faceOffsets[f+1],u=mesh.facePoints[lo];
        if(group)body=group[u];
        const Point a=old[u],da=end[u]-a;
        for(int j=lo+1;j+1<hi;++j){
            const int v=mesh.facePoints[j],w=mesh.facePoints[j+1];
            const Point b=old[v],c=old[w],db=end[v]-b,dc=end[w]-c;
            const Point x=b-a,y=c-a,dx=db-da,dy=dc-da,q=da+db+dc;
            sum.a+=dot(q,cross(x,y))/6;
            sum.b+=dot(q,cross(dx,y)+cross(x,dy))/12;
            sum.c+=dot(q,cross(dx,dy))/18;
        }
    }
    if(!group){
        for(int shift=16;shift;shift/=2){
            sum.a+=__shfl_down_sync(0xffffffff,sum.a,shift);
            sum.b+=__shfl_down_sync(0xffffffff,sum.b,shift);
            sum.c+=__shfl_down_sync(0xffffffff,sum.c,shift);
        }
        if(threadIdx.x%32)return;
    }
    if(i<count){
        atomicAdd(&curves[body].a,sum.a);
        atomicAdd(&curves[body].b,sum.b);
        atomicAdd(&curves[body].c,sum.c);
    }
}
__global__ void balanceVolumeCurve(int bodies,const VolumeCurve* curves,double* factors){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=bodies)return;
    const VolumeCurve v=curves[i];
    const double wanted=factors[i];
    double t=1;
    for(int j=0;j<12;++j){
        const double actual=t*(v.a+t*(v.b+t*v.c)),defect=actual-wanted;
        if(isfinite(actual)&&fabs(defect)<=64*std::numeric_limits<double>::epsilon()*(fabs(wanted)+fabs(v.a)+fabs(v.b)+fabs(v.c))){
            factors[i]=t;return;
        }
        const double slope=v.a+t*(2*v.b+3*v.c*t);
        if(!isfinite(slope)||slope==0)break;
        t-=defect/slope;
        if(!(t>=0)||!isfinite(t))break;
    }
    factors[i]=-1;
}
__global__ void applyVolumeScale(int n,const int* group,const double* factors,const Point* old,Point* end){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        const double t=factors[group?group[i]:0];
        if(t>=0&&t!=1)end[i]=old[i]+(end[i]-old[i])*t;
    }
}
}

bool SweepResidualEvaluation::balanceVolume(int faceCount,const std::vector<double>& target,
    const std::vector<int>& pointBody){
    auto& d=*data_;auto& owner=*d.owner->data_;
    if(faceCount<=0||faceCount>owner.constrained||target.empty()||d.currentEndpoint!=d.endpoint.pointer
        ||(target.size()>1&&pointBody.size()!=std::size_t(d.points)))return false;
    Array<VolumeCurve> curves;Array<double> factors;Array<int> group;
    PinnedTransferQueue::Operation pending(d.transfer);
    curves.reserve(target.size());factors.upload(target,d.transfer);
    if(target.size()>1)group.upload(pointBody,d.transfer);
    checked(cudaMemsetAsync(curves.pointer,0,sizeof(VolumeCurve)*target.size(),d.stream));
    const int n=std::max(32,workPlan().faceBlockThreads/32*32);
    sumVolumeCurve<<<(faceCount+n-1)/n,n,0,d.stream>>>(owner.topology(),owner.faceIds.pointer,faceCount,
        d.old.pointer,d.endpoint.pointer,group.pointer,curves.pointer);
    balanceVolumeCurve<<<(target.size()+n-1)/n,n,0,d.stream>>>(target.size(),curves.pointer,factors.pointer);
    applyVolumeScale<<<(d.points+n-1)/n,n,0,d.stream>>>(d.points,group.pointer,factors.pointer,d.old.pointer,d.endpoint.pointer);
    checked(cudaGetLastError());
    std::vector<double> result;
    factors.download(result,target.size(),d.transfer);d.transfer.finish();
    for(double t:result)if(!(t>=0)||!std::isfinite(t))return false;
    return true;
}
