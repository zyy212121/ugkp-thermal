// Kinematic expansion uses the same retained inventory as elasticity. Compare
// eigenstrains on the retained reference volume, never retreat by pyrolysis mass.
namespace implicitWindowGpu {
__device__ inline void reduceExpansion(FreeBodyTotals& x,double value,int field,bool single){
    if(single){
        for(int s=16;s;s/=2)value+=__shfl_down_sync(0xffffffff,value,s);
        if(threadIdx.x%32)return;
    }
    if(value!=0)atomicAdd(x.sum+field,value);
}
__global__ void integrateFreeBody(int n,const SolidQ* base,const SolidQ* next,const PhysicsConfig* physics,
    const int* map,const double* removed,FreeBodyTotals* totals,DeviceContext* diagnostics){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    int body=0;
    double delta=0,oldV=0,moment=0,shift=0;
    if(c<n){
        if(map)body=map[c];
        const auto& p=*physics;
        const auto& law=p.constitutive;
        const auto& q0=base[c];const auto& q1=next[c];
        double newV=0;
        for(int k=0;k<Nc;++k){
            if(q0.condensed[k]==0&&q1.condensed[k]==0)continue;
            oldV+=double(q0.condensed[k])/p.condensed[k].rho;
            newV+=double(q1.condensed[k])/p.condensed[k].rho;
        }
        oldV=oldV/(1.-q0.porosity)-(removed?removed[c]:0.);
        newV/=1.-q1.porosity;
        const auto& motion=p.meshMotion;
        const double beta=motion.volumetricExpansionCoefficient;
        MaterialTemperature a{},b{};
        if(!isfinite(oldV)||!(newV>0)||!isfinite(newV)
            ||!recoverSolid(q0,p,a)||!recoverSolid(q1,p,b)){
            fail(diagnostics,38531,EntityKind::Cell,c,newV);
        }else{
            const double t0=(double(a.high)-motion.referenceTemperature)+a.low;
            const double t1=(double(b.high)-motion.referenceTemperature)+b.low;
            const double e0=volumetricEigenstrain(law,conversion(law,q0),t0,beta);
            const double e1=volumetricEigenstrain(law,conversion(law,q1),t1,beta);
            const double dilation=expm1(e0);
            shift=newV-oldV;
            moment=oldV*dilation;
            delta=newV*(1+dilation)*expm1(e1-e0)+shift*dilation;
            if(!isfinite(delta))fail(diagnostics,38531,EntityKind::Cell,c,delta);
        }
    }
    auto& v=totals[body];
    reduceExpansion(v,delta,0,!map);
    reduceExpansion(v,oldV,1,!map);
    reduceExpansion(v,moment,2,!map);
    reduceExpansion(v,shift,3,!map);
}
__global__ void integrateFreeArea(int n,const int* owners,const int* map,const Real* areas,
    FreeBodyTotals* totals,DeviceContext* diagnostics){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int b=map&&i<n?map[owners[i]]:0;
    const double area=i<n?areas[i]:0;
    if(i<n&&(!(area>0)||!isfinite(area)))fail(diagnostics,38532,EntityKind::Face,i,area);
    reduceExpansion(totals[b],area,4,!map);
}
__global__ void distributeFreeExpansion(int n,int bodies,const int* owners,const int* map,const Real* areas,
    const FreeBodyTotals* totals,Real* targets,DeviceContext* diagnostics){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n&&i>=bodies)return;
    const int b=i<n?(map?map[owners[i]]:0):i;
    const auto& v=totals[b].sum;
    const double change=v[0]-v[3]*(v[2]/v[1]);
    if(i<n){
        const double target=change*areas[i]/v[4];
        if(!isfinite(target))fail(diagnostics,38533,EntityKind::Face,i,target);
        targets[i]=target;
    }
    if(i<bodies){
        const auto& body=totals[i].sum;
        if(!(body[1]>0)||(body[4]<=0&&body[0]*body[1]!=body[3]*body[2]))
            fail(diagnostics,38533,EntityKind::Cell,i,body[1]);
    }
}
}

bool gpuFreeExpansion(MaterialBackend& b,const std::vector<int>& component,int bodies,
    std::uint64_t hash,const SurfaceMesh& surface,
    std::vector<Real>& targets,std::vector<SolidQ>& inventory,std::string& error){
    using namespace implicitWindowGpu;
    auto& s=b.implicit;
    const int n=b.initial.size(),nf=surface.area.size();
    const bool coupled=hasSurfaceRecession(b.physics.meshMotion.policy);
    if(n<=0||bodies<=0||component.size()!=std::size_t(n)||b.next.size()!=std::size_t(n)
        ||(coupled&&s.freeRemoval.size()!=std::size_t(n))||surface.solidCell.size()!=surface.area.size()){
        error="inconsistent free expansion inventory or surface";return false;
    }
    const auto stream=b.stream.get();
    if(!hash||s.freeHash!=hash||s.freeOwners.size()!=surface.solidCell.size()){
        for(int c:surface.solidCell)if(c<0||c>=n){error="invalid expansion surface owner";return false;}
        if(!b.upload(s.freeOwners,surface.solidCell)||(bodies>1&&!b.upload(s.freeBody,component)))return b.failure(error);
        s.freeHash=hash;
    }
    if(!b.upload(s.freeArea,surface.area)
        ||!b.allocate(s.freeTargets,nf)||!b.allocate(s.freeTotals,bodies)||!s.freeTotals.zero(stream))return b.failure(error);
    const int* map=bodies>1?s.freeBody.data():nullptr;
    const int threads=std::max(32,(ugkp::gpu::workPlan().materialBlockThreads/32)*32);
    integrateFreeBody<<<blocks(n,threads),threads,0,stream>>>(n,b.initial.data(),b.next.data(),b.devicePhysics.data(),
        map,coupled?s.freeRemoval.data():nullptr,s.freeTotals.data(),b.diagnostics.device());
    if(nf)integrateFreeArea<<<blocks(nf,threads),threads,0,stream>>>(nf,s.freeOwners.data(),map,s.freeArea.data(),
        s.freeTotals.data(),b.diagnostics.device());
    distributeFreeExpansion<<<blocks(std::max(nf,bodies),threads),threads,0,stream>>>(nf,bodies,s.freeOwners.data(),map,
        s.freeArea.data(),s.freeTotals.data(),s.freeTargets.data(),b.diagnostics.device());
    if(!b.fault.check(cudaGetLastError(),"free expansion")||!b.read(s.freeTargets,targets)||!b.read(b.next,inventory))return b.failure(error);
    return b.finish(error);
}
