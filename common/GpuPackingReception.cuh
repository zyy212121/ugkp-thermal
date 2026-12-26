#pragma once
#include "GpuParticleCellReduction.cuh"
#include "ParticleResidentInterval.H"
#include "GpuPackingMassGrid.cuh"

template<bool Preview>
__device__ int trackOneParticleLocalFaceWalk(DeviceState&,int,GPU_OPERATOR_TIME);

// Store an upper bound on the mass of whole parcels. The rounding direction
// also applies to releases following rejection and to a failed inlet allocation.
__device__ inline bool modifyPackingMass(double* value, double amount, double limit, double* updated=nullptr)
{
    auto* bits=reinterpret_cast<unsigned long long*>(value);
    auto old=atomicCAS(bits,0ULL,0ULL);
    for (;;)
    {
        const double mass=__dadd_ru(__longlong_as_double(old),amount);
        if (!(mass<=limit)) return false;
        const auto seen=atomicCAS(bits,old,__double_as_longlong(mass));
        if (seen==old)
        {
            if (updated) *updated=mass;
            return true;
        }
        old=seen;
    }
}

__device__ inline bool tryPackingTransit(DeviceState& s,int i,int donor,int next)
{
    if (s.reception.crossings[1+i]==next) return false;
    const double m=packingMassAsDouble(s.pm[i]);
    if (!modifyPackingMass(s.reception.mass+next,m,packingMassLimit(s,next))) return false;
    modifyPackingMass(s.reception.mass+donor,-m,std::numeric_limits<double>::infinity());
    return true;
}

__device__ inline void recordPackingBedHit(DeviceState& s,int i,int plane,GPU_OPERATOR_TIME remaining)
{
    auto& r=s.reception;
    const int c=s.cellFaceNeighbor[plane];
    r.bucket[1+atomicAdd(r.bedActive,1)]=i;
    r.next[i]=plane;
    r.bedRemaining[i]=remaining;
    addPackingMassGroup(&r.bed[c].incoming,c,s.pm[i]);
}

template<int N>
__device__ __forceinline__ bool reducePackingRecipients(int c,double (&v)[N])
{
    return combineParticleCell<32>(c,[&](unsigned mask,int lane)
    {
        #pragma unroll
        for (int j=0;j<N;++j) v[j]+=__shfl_sync(mask,v[j],lane);
    });
}

__device__ inline void addPackingBedMoments(ugkp::PackingBedCell& bed,const double* x)
{
    atomicAdd(&bed.mobile,x[0]);
    for(int a=0;a<3;++a) atomicAdd(&bed.momentum[a],x[a+1]);
}

__global__ void measurePackingBedKernel(DeviceState* sp)
{
    auto& s=*sp;
    auto& r=s.reception;
    if (!*r.bedActive) return;
    if (!threadIdx.x && !blockIdx.x) r.bedWave=r.bedSweep=0;
    __shared__ BlockKeySums<4> sums;
    sums.clear();
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
    {
        if (s.pStatus[i]!=1) continue;
        const int c=s.pCellId[i];
        if (c<0 || c>=s.nCells || !(r.bed[c].incoming>0)) continue;
        auto& bed=r.bed[c];
        const double m=packingMassAsDouble(s.pm[i]);
#if GPU_OPERATOR_THERMAL
        if (s.pStuck[i]!=0)
        {
            addPackingMassGroup(&bed.fixed,c,s.pm[i]);
            continue;
        }
#endif
        double x[4]={m,m*s.pux[i],m*s.puy[i],m*s.puz[i]};
        if(reducePackingRecipients(c,x) && !sums.add(c,x)) addPackingBedMoments(bed,x);
    }
    sums.flush([&](int c,const double* x) { addPackingBedMoments(r.bed[c],x); });
}

__device__ inline double packingBedThetaIncrement(const ugkp::PackingBedCell& bed)
{
    return (2.0/3.0)*fmax(0.,bed.fluctuationEnergy)/(bed.mobile+bed.incidentMass);
}

__device__ inline double packingNormalImpulse(const ugkp::PackingBedCell& bed,const double* normal)
{
    return bed.impulse[0]*normal[0]+bed.impulse[1]*normal[1]+bed.impulse[2]*normal[2];
}

// With a single local reaction, round the net velocity once. Otherwise
// two large, nearly cancelling stores can swallow a small outward kick.
__device__ inline void packingOwnRecoil(ugkp::PackingBedCell& bed,int i,const double* j,double scale)
{
    bed.leader=i+1;
    for (int a=0;a<3;++a) bed.predictor[a]=scale*j[a];
}

// Reproduce the incident and bed velocity stores in their actual order.
__device__ inline double packingPressureMidpoint(GpuReal u,GpuReal old,double dv,double recoil,GpuReal shift)
{
    const GpuReal a=GpuReal(GpuReal(old-dv)+recoil);
    const GpuReal b=GpuReal(GpuReal(u-dv)+recoil);
    return 0.5*flightVelocitySum(a,b,shift);
}

// The normal projection can lose a tangential cancellation from the
// approved kick. Bound this contact (including its own recoil) before
// booking work or momentum. Other parcels' reactions remain bed motion.
template<bool Joint>
__device__ __forceinline__ double packingSafePressure
(
    const DeviceState& s,int i,int c,GpuTime dt,int paid,const PackingPressureFaces* faces,
    double amount,double m,double own,const double* direction,const double* reaction,double direct=1.,
    const double* prior=nullptr
)
{
    const int begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
    const auto tol=cellClassificationTolerance(s,c);
    const auto free=Joint ? faces->free : packingEndpoint(s,{i,0,0,0},dt,0);
    const auto shift=particleFlightShift(s,i);
    for (int attempt=0;attempt<3;++attempt)
    {
        double dv[3],recoil[3];
        for (int a=0;a<3;++a)
        {
            dv[a]=Joint ? (amount*direct)*direction[a]/m : (amount/m*direct)*direction[a];
            recoil[a]=own>0 ? ((Joint && prior ? prior[a] : 0.)+amount*reaction[a])/own : 0;
        }
        const PackingEndpoint actual={
            s.px[i]+dt*packingPressureMidpoint(s.pux[i],s.puxOld[i],dv[0],recoil[0],shift.x),
            s.py[i]+dt*packingPressureMidpoint(s.puy[i],s.puyOld[i],dv[1],recoil[1],shift.y),
            s.pz[i]+dt*packingPressureMidpoint(s.puz[i],s.puzOld[i],dv[2],recoil[2],shift.z)};
        double fraction=1;
        for (int p=begin;p<end;++p)
        {
            if (!Joint && p==paid) continue;
            auto d0=packingDistance(s,p,free);
            const auto d1=packingDistance(s,p,actual);
            if ((d0>tol)==(d1>tol)) continue;
            if constexpr (Joint)
            {
                if ((d0>tol)!=(packingDistance(s,p,faces->trial)>tol)) continue;
                if (paid>=0 && (paid==p || packingSamePlane(s,p,paid))) continue;
                if (prior && own>0)
                {
                    const PackingEndpoint base={
                        s.px[i]+dt*packingPressureMidpoint(s.pux[i],s.puxOld[i],0.,prior[0]/own,shift.x),
                        s.py[i]+dt*packingPressureMidpoint(s.puy[i],s.puyOld[i],0.,prior[1]/own,shift.y),
                        s.pz[i]+dt*packingPressureMidpoint(s.puz[i],s.puzOld[i],0.,prior[2]/own,shift.z)};
                    d0=packingDistance(s,p,base);
                    if ((d0>tol)==(d1>tol)) continue;
                }
            }
            else if (paid>=0 && packingSamePlane(s,p,paid)) continue;
            // Back off from the first unpaid crossing. Recheck after
            // rounding, with one conservative retry at a tie.
            fraction=fmin(fraction,attempt ? 0.5 :
                (tol-d0)/(d1-d0)*(1-8*std::numeric_limits<GpuReal>::epsilon()));
        }
        if (fraction==1) return amount;
        if (!(fraction>0)) break;
        amount*=fraction;
    }
    return 0;
}

struct JointFaces : PackingPressureFaces
{
    int plane,receiver;
    __device__ int target(const DeviceState& s,int c,int p) const
    {
        if (plane>=0) return p==plane ? receiver : -1;
        return PackingPressureFaces::target(s,c,p);
    }
};

__device__ inline JointFaces jointFaces(const DeviceState& s,int i,GpuTime dt)
{
    const auto& r=s.reception;
    const int c=s.pCellId[i],slot=r.crossings[1+i];
    if (r.bedRemaining[i]<0)
        return {packingPressureFaces(s,s.packingParcelKicks[slot],c,dt,GpuReal(-r.bedRemaining[i])),-1,-1};
    const auto free=packingEndpoint(s,{i,0,0,0},dt,0);
    return {{free,free,cellClassificationTolerance(s,c)},slot<0 ? ~slot : slot,
            slot<0 ? c : s.cellFaceNeighbor[slot]};
}

struct JointReaction
{
    double j[3],work;
};

struct JointPackingImpulse
{
    JointReaction local,remote;
    double step,work,norm,sum[3],direct[3],mass;
    int peer;
    bool single;
};

template<class Visit>
__device__ inline void jointPackingReactions(const DeviceState& s,int i,
    const JointFaces& faces,Visit visit)
{
    const auto& r=s.reception;
    const int c=s.pCellId[i],begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
    const auto kick=faces.plane<0 ? s.packingParcelKicks[r.crossings[1+i]] : PackingParcelKick<GpuReal>{};
    const auto& source=r.bed[c];
    const double own=source.mobile+source.fixed,m=packingMassAsDouble(s.pm[i]);
    const double u[3]={double(s.pux[i]),double(s.puy[i]),double(s.puz[i])};
    double velocity[3];
    for (int a=0;a<3;++a) velocity[a]=u[a]+(own>0 ? source.impulse[a]/own : 0);
    for (int first=begin;first<end;++first)
    {
        const int t=faces.target(s,c,first);
        if (t<0 || t>=s.nCells) continue;
        bool seen=false;
        for (int p=begin;p<first;++p)
            if (faces.target(s,c,p)==t) { seen=true; break; }
        if (seen) continue;
        const auto& b=r.bed[t];
        const double total=b.mobile+b.fixed;
        if (!(total>0) || (t==c && !(total>m))) continue;
        const double sign=t==c ? -1. : 1.;
        const double response=t==c ? (total-m)/total : 1.;
        double relative[3],scale=1;
        for (int a=0;a<3;++a)
        {
            const double v=velocity[a];
            const double w=(b.momentum[a]+b.impulse[a]*(b.mobile/total))/total;
            relative[a]=v-w;
            scale=fmax(scale,fmax(fabs(v),fabs(w)));
        }
        JointReaction x{};
        for (int p=first;p<end;++p)
        {
            if (p!=first && faces.target(s,c,p)!=t) continue;
            bool duplicate=false;
            for (int q=first;q<p;++q)
                if (packingSamePlane(s,p,q) && faces.target(s,c,q)==t)
                { duplicate=true; break; }
            if (duplicate) continue;
            const double n[3]={s.planeNx[p],s.planeNy[p],s.planeNz[p]};
            const double approach=relative[0]*n[0]+relative[1]*n[1]+relative[2]*n[2];
            const double limit=faces.plane>=0 ? r.bedRemaining[i] :
                sign*r.bedRemaining[i]*(double(kick.dx)*n[0]+double(kick.dy)*n[1]+double(kick.dz)*n[2]);
            if (!(sign*approach>8*std::numeric_limits<GPU_OPERATOR_REAL>::epsilon()*scale)
                || !(limit>0)) continue;
            const double j=sign*m*fmin(sign*approach,limit)/response;
            x.work+=j*approach;
            for (int a=0;a<3;++a) x.j[a]+=j*n[a];
        }
        if (x.work>0) visit(t,x);
    }
}

__device__ inline JointPackingImpulse jointPressureTrial
(const DeviceState& s,int i,const JointFaces& faces)
{
    JointPackingImpulse x{};
    x.peer=-1;
    x.mass=packingMassAsDouble(s.pm[i]);
    if (!(x.mass>0)) return x;
    const int c=s.pCellId[i];
    const auto& r=s.reception;
    const auto& source=r.bed[c];
    const double own=source.mobile+source.fixed;
    jointPackingReactions(s,i,faces,[&](int t,const JointReaction& y)
    {
        if (t==c) x.local=y;
        else if (x.peer==-1) { x.peer=t; x.remote=y; }
        else x.peer=-2;
        x.work+=y.work;
        const auto& b=r.bed[t];
        const double total=b.mobile+b.fixed;
        for (int a=0;a<3;++a)
        {
            x.sum[a]+=y.j[a];
            x.norm+=y.j[a]*y.j[a]*b.mobile/(total*total);
        }
    });
    if (!(x.work>0)) return x;
    x.single=source.incoming==x.mass && x.local.work>0;
    for (int a=0;a<3;++a)
    {
        const double local=own>0 ? x.local.j[a]/own : 0;
        x.direct[a]=x.single ? (x.sum[a]-x.local.j[a])+x.local.j[a]*((own-x.mass)/own) : x.sum[a];
        x.norm+=x.sum[a]*(x.sum[a]/x.mass-2*local);
    }
    x.step=x.norm>x.work ? x.work/x.norm : 1.;
    return x;
}

template<class Visit>
__device__ inline void visitJointReactions(const DeviceState& s,int i,
    const JointFaces& faces,const JointPackingImpulse& x,Visit visit)
{
    if (x.peer==-2) jointPackingReactions(s,i,faces,visit);
    else
    {
        if (x.local.work>0) visit(s.pCellId[i],x.local);
        if (x.peer>=0) visit(x.peer,x.remote);
    }
}

__device__ inline double limitJointPressure(const DeviceState& s,int i,GpuTime dt,
    const JointFaces& faces,const JointPackingImpulse& x,
    double amount,double scale,const double* recoil,bool combined=false,bool partial=false)
{
    const auto& r=s.reception;
    const int c=s.pCellId[i],begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
    const auto kick=faces.plane<0 ? s.packingParcelKicks[r.crossings[1+i]] : PackingParcelKick<GpuReal>{};
    const double own=x.single ? 0. : r.bed[c].mobile+r.bed[c].fixed;
    const double* prior=combined && own>0 ? r.bed[c].impulse : nullptr;
    double net[3];
    for (int a=0;a<3;++a)
    {
        net[a]=scale*x.direct[a]/x.mass-(own>0 ? recoil[a]/own : 0.);
    }
    for (int p=begin;p<end;++p)
    {
        const int t=faces.target(s,c,p);
        if (t<0 || t>=s.nCells) continue;
        const double sign=t==c ? -1. : 1.;
        const double change=sign*(net[0]*s.planeNx[p]+net[1]*s.planeNy[p]+net[2]*s.planeNz[p]);
        const double cap=faces.plane>=0 ? r.bedRemaining[i] : sign*r.bedRemaining[i]*(double(kick.dx)*s.planeNx[p]+
            double(kick.dy)*s.planeNy[p]+double(kick.dz)*s.planeNz[p]);
        if (change>0 && cap>=0)
        {
            const double shift=prior ? sign*(prior[0]*s.planeNx[p]+prior[1]*s.planeNy[p]+prior[2]*s.planeNz[p])/own : 0.;
            amount=fmin(amount,fmax(0.,cap+shift)/change);
        }
    }
    return packingSafePressure<true>(s,i,c,dt,partial ? -1 : faces.plane,&faces,amount,x.mass,own,x.direct,recoil,scale,prior);
}

__device__ inline void applyJointPressure(DeviceState& s,int i,const JointPackingImpulse& x,double step)
{
    if (!(step>0)) return;
    const int c=s.pCellId[i];
    auto& source=s.reception.bed[c];
    if (x.single) packingOwnRecoil(source,i,x.local.j,step);
    invalidatePackingPrediction(s,i,c);
    const double dx=step*x.direct[0]/x.mass,dy=step*x.direct[1]/x.mass,dz=step*x.direct[2]/x.mass;
    s.pux[i]-=dx; s.puy[i]-=dy; s.puz[i]-=dz;
    s.puxOld[i]-=dx; s.puyOld[i]-=dy; s.puzOld[i]-=dz;
}

__device__ inline double jointBedEnergy(DeviceState& s,int i,int target,double m,double energy)
{
    if (target==s.pCellId[i]) return energy;
    const double mobile=s.reception.bed[target].mobile;
    const double specific=energy/(m+mobile);
    s.pTheta[i]+=(2./3.)*specific;
    return mobile*specific;
}

__device__ __noinline__ void solveJointPackingPressure(DeviceState& s,int i,GpuTime dt,bool partial)
{
    auto& r=s.reception;
    const auto faces=jointFaces(s,i,dt);
    const auto x=jointPressureTrial(s,i,faces);
    if (!(x.work>0)) return;
    const double step=limitJointPressure(s,i,dt,faces,x,x.step,1.,x.local.j,true,partial);
    if (!(step>0)) return;
    const double loss=step*(x.work-0.5*step*x.norm);
    visitJointReactions(s,i,faces,x,[&](int t,const JointReaction& y)
    {
        auto& b=r.bed[t];
        for (int a=0;a<3;++a)
            b.impulse[a]+=step*y.j[a];
        b.fluctuationEnergy+=jointBedEnergy(s,i,t,x.mass,loss*(y.work/x.work));
    });
    applyJointPressure(s,i,x,step);
}

struct PackingWave
{
    bool wide;
    __device__ __forceinline__ void sync() const
    {
        if (wide) packingCg::this_grid().sync();
        else __syncthreads();
    }
    __device__ __forceinline__ bool any(bool condition,int& word,int tag) const
    {
        const int flag=__syncthreads_or(condition);
        if(!wide) return flag!=0;
        if(flag && threadIdx.x==0) atomicExch(&word,tag);
        sync();
        return word==tag;
    }
};

__device__ __forceinline__ void joinPackingBeds(int* parent,int a,int b)
{
    while (a!=b)
    {
        const int hi=max(a,b),lo=min(a,b);
        const int previous=atomicMin(parent+hi,lo);
        if (previous==hi) break;
        a=lo;
        b=previous;
    }
}

__device__ inline int jointRoot(const int* parent,int c)
{
    while (parent[c]!=c) c=parent[c];
    return c;
}

struct JointPackingTask
{
    int c;
    JointFaces faces;
    JointPackingImpulse x;
};

__device__ inline bool needsJointPressure(const DeviceState& s,int i,double limit)
{
    if (limit<0) return true;
    const auto& r=s.reception;
    const double incoming=r.bed[s.pCellId[i]].incoming;
    return incoming>0 && (r.crossings[1+i]>=0 || incoming>packingMassAsDouble(s.pm[i]));
}

__device__ inline int jointParcel(const DeviceState& s,int k)
{
    const auto& r=s.reception;
    const int entry=r.bucket[1+k],i=entry<0 ? ~entry : entry;
    return needsJointPressure(s,i,r.bedRemaining[i]) ? i : -1;
}

__device__ __noinline__ JointPackingTask predictJointPressure(const DeviceState& s,int i,GpuTime dt,bool partial)
{
    const auto faces=jointFaces(s,i,dt);
    auto x=jointPressureTrial(s,i,faces);
    if (x.work>0) x.step=limitJointPressure(s,i,dt,faces,x,x.step,1.,x.local.j,false,partial);
    return {s.pCellId[i],faces,x};
}

__device__ __noinline__ void solveJointPackingComponents
(DeviceState& s,int count,GpuTime requestedDt,PackingWave wave)
{
    auto& r=s.reception;
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const int stride=wave.wide ? int(blockDim.x*gridDim.x) : int(blockDim.x);
    const auto dt=ugkwp::particleResidentStepDt(s,requestedDt);
    auto* parent=r.arrivals;
    auto* listed=r.bucketEnd;
    auto* cells=r.queue+1;
    auto* bound=r.credit;
    for (long long k=tid;k<count;k+=stride)
    {
        const int i=jointParcel(s,k);
        if (i<0) continue;
        const int c=s.pCellId[i],begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
        const auto faces=jointFaces(s,i,dt);
        for (int p=begin-1;p<end;++p)
        {
            const int t=p<begin ? c : faces.target(s,c,p);
            if (t<0 || t>=s.nCells || !particleGroupLeader(t)) continue;
            atomicExch(parent+t,t);
            atomicExch(listed+t,0);
        }
    }
    wave.sync();
    JointPackingTask first;
    const auto parcel=[&](long long k,int i)
    {
        return k==tid ? first : predictJointPressure(s,i,dt,r.bucket[1+k]<0);
    };
    for (long long k=tid;k<count;k+=stride)
    {
        const int i=jointParcel(s,k);
        if (i<0) continue;
        const auto task=predictJointPressure(s,i,dt,r.bucket[1+k]<0);
        if (k==tid) first=task;
        const int c=task.c,begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
        for (int p=begin-1;p<end;++p)
        {
            const int t=p<begin ? c : task.faces.target(s,c,p);
            if (t<0 || t>=s.nCells) continue;
            if (particleGroupLeader(t) && !atomicExch(listed+t,1))
                cells[atomicAdd(r.queue,1)]=t;
            if (t!=c && particleGroupLeader(p)) joinPackingBeds(parent,c,t);
        }
        const auto& x=task.x;
        if (x.step>0)
            visitJointReactions(s,i,task.faces,x,[&](int t,const JointReaction& y)
            {
                double j[3]={x.step*y.j[0],x.step*y.j[1],x.step*y.j[2]};
                if (reducePackingRecipients(t,j))
                    for (int a=0;a<3;++a) atomicAdd(&r.bed[t].trial[a],j[a]);
            });
    }
    wave.sync();
    const int n=r.queue[0];
    for (int j=tid;j<n;j+=stride)
    {
        const int t=cells[j],root=jointRoot(parent,t);
        const auto& b=r.bed[t];
        const double total=b.mobile+b.fixed;
        if (!(b.mobile>0)) continue;
        double q=0;
        for (int a=0;a<3;++a) q+=b.trial[a]*b.trial[a];
        atomicAdd(&r.bed[root].trialNorm,q*b.mobile/(total*total));
    }
    for (long long k=tid;k<count;k+=stride)
    {
        const int i=jointParcel(s,k);
        if (i<0) continue;
        const auto task=parcel(k,i);
        const auto& x=task.x;
        if (!(x.step>0)) continue;
        const int root=jointRoot(parent,task.c);
        const auto& b=r.bed[task.c];
        const double own=b.mobile+b.fixed;
        double q=0;
        for (int a=0;a<3;++a)
        {
            const double d=x.step*x.sum[a];
            q+=d*(d/x.mass-(own>0 ? 2*b.trial[a]/own : 0.));
        }
        double wq[2]={x.step*x.work,q};
        if (reducePackingRecipients(root,wq))
        {
            atomicAdd(&r.bed[root].trialWork,wq[0]);
            atomicAdd(&r.bed[root].trialNorm,wq[1]);
        }
    }
    wave.sync();
    for (int j=tid;j<n;j+=stride)
    {
        const int t=cells[j];
        if (parent[t]!=t) continue;
        auto& b=r.bed[t];
        const double ratio=b.trialWork>0 ? fmax(0.,b.trialNorm/b.trialWork) : 0.;
        const double lambda=ratio>1 ? 1./ratio : 1.;
        b.trialNorm=ratio;
        b.trialWork=lambda;
        bound[t]=__double_as_longlong(lambda);
    }
    wave.sync();
    for (int pass=0;pass<3;++pass)
    {
        bool retry=false;
        for (long long k=tid;k<count;k+=stride)
        {
            const int i=jointParcel(s,k);
            if (i<0) continue;
            const int root=jointRoot(parent,s.pCellId[i]);
            const double lambda=r.bed[root].trialWork;
            if (!(lambda>0)) continue;
            const auto task=parcel(k,i);
            const auto& x=task.x;
            if (!(x.mass>0)) continue;
            const double safe=limitJointPressure(s,i,dt,task.faces,x,lambda,x.step,r.bed[task.c].trial,true,r.bucket[1+k]<0);
            if (safe<lambda)
            {
                const double next=pass==2 || !(safe>0) ? 0. : safe;
                atomicMin(bound+root,static_cast<unsigned long long>(__double_as_longlong(next)));
                retry|=next>0;
            }
        }
        if (!wave.any(retry,r.bedSweep,pass+1)) break;
        for (int j=tid;j<n;j+=stride)
        {
            const int t=cells[j];
            if (parent[t]==t) r.bed[t].trialWork=__longlong_as_double(bound[t]);
        }
        wave.sync();
    }
    for (long long k=tid;k<count;k+=stride)
    {
        const int i=jointParcel(s,k);
        if (i<0) continue;
        const auto task=parcel(k,i);
        const auto& x=task.x;
        const int root=jointRoot(parent,task.c);
        r.bucket[1+k]=i;
        const double lambda=__longlong_as_double(bound[root]);
        const double step=lambda*x.step;
        if (!(step>0)) continue;
        const double share=step*(1.-0.5*lambda*r.bed[root].trialNorm);
        visitJointReactions(s,i,task.faces,x,[&](int t,const JointReaction& y)
        {
            double energy[1]={jointBedEnergy(s,i,t,x.mass,share*y.work)};
            if (reducePackingRecipients(t,energy)) atomicAdd(&r.bed[t].fluctuationEnergy,energy[0]);
        });
        applyJointPressure(s,i,x,step);
    }
    wave.sync();
    for (int j=tid;j<n;j+=stride)
    {
        const int t=cells[j];
        const double lambda=__longlong_as_double(bound[jointRoot(parent,t)]);
        auto& b=r.bed[t];
        for (int a=0;a<3;++a)
        {
            b.impulse[a]+=lambda*b.trial[a];
            b.trial[a]=0;
        }
        b.trialNorm=b.trialWork=0;
    }
}

template<bool Pressure>
__global__ void solvePackingBedKernel(DeviceState* sp,GpuTime requestedDt)
{
    auto& s=*sp;
    auto& r=s.reception;
    const int count=*r.bedActive;
    if (!count) return;
    const PackingWave wave{count>(Pressure ? 1 : 2)*packingBedThreads && gridDim.x>1};
    if (!wave.wide && blockIdx.x) return;
    const int stride=wave.wide ? int(blockDim.x*gridDim.x) : packingBedThreads;
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int maxSweeps=Pressure ? 1 : 16;
    int tag=0;
    for (int sweep=0;sweep<maxSweeps;++sweep)
    {
        bool changed=false,hasJoint=false;
        for (long long base=0;base<count;base+=stride)
        {
            ++tag;
            const int k=base+tid<count ? int(base+tid) : count;
            const int entry=k<count ? r.bucket[1+k] : 0;
            const int i=entry<0 ? ~entry : entry;
            const double limit=Pressure && k<count ? r.bedRemaining[i] : 0.;
            const bool joint=Pressure && k<count && needsJointPressure(s,i,limit);
            if constexpr (Pressure) if (!joint && entry<0) r.bucket[1+k]=i;
            int donor=0, target=0, face=0;
            double impulse=0, m=0, approach=0, normal[3]={};
            double priorBed=0, priorSource=0;
            bool resetTrial=false;
            double direct=1., outgoing=0.;
            if (k<count && !joint)
            {
                face=Pressure ? r.crossings[1+i] : r.next[i];
                const bool local=Pressure && face<0;
                const int p=local ? ~face : face;
                donor=s.pCellId[i];
                target=local ? donor : s.cellFaceNeighbor[p];
                const auto& bed=r.bed[target];
                const auto& source=r.bed[donor];
                const double total=bed.mobile+bed.fixed;
                if (total>0 && (local || target!=donor))
                {
                    const double sign=local ? -1. : 1.;
                    normal[0]=sign*s.planeNx[p]; normal[1]=sign*s.planeNy[p]; normal[2]=sign*s.planeNz[p];
                    const double u[3]={double(s.pux[i]),double(s.puy[i]),double(s.puz[i])};
                    const double own=source.mobile+source.fixed;
                    const double invOwn=own>0 ? 1./own : 0.;
                    const double invTotal=1./total;
                    constexpr bool wideMass=sizeof(*s.pm)>sizeof(float);
                    const bool divideSource=Pressure || (wideMass && !isfinite(invOwn));
                    const bool divideBed=Pressure || (wideMass && !isfinite(invTotal));
                    double scale=1;
                    for (int a=0;a<3;++a)
                    {
                        const double recoil=own>0
                            ? (divideSource ? source.impulse[a]/own : source.impulse[a]*invOwn) : 0.;
                        const double v=u[a]+recoil;
                        const double b=divideBed ? bed.momentum[a]/total : bed.momentum[a]*invTotal;
                        approach+=(v-b)*normal[a];
                        scale=fmax(scale,fmax(fabs(v),fabs(b)));
                    }
                    m=packingMassAsDouble(s.pm[i]);
                    if (approach>8*std::numeric_limits<GPU_OPERATOR_REAL>::epsilon()*scale)
                    {
                        if constexpr (Pressure) priorBed=packingNormalImpulse(bed,normal);
                        if (source.incoming>0) priorSource=packingNormalImpulse(source,normal);
                        impulse=m*approach;
                        if constexpr (Pressure)
                        {
                            // A lone local reaction has effective inverse mass
                            // 1/m - 1/total. Its own recoil is not a competing
                            // contact. Keep the batch bound for shared beds.
                            const double response=local ? (total-m)/total : 1.;
                            if (local && bed.incoming==m)
                            {
                                direct=response;
                                impulse=response>0 ? m*fmin(approach,limit)/response : 0.;
                            }
                            else
                            {
                                if (source.incoming>0) impulse*=0.5;
                                impulse/=1+bed.incoming*bed.mobile/(total*total);
                                impulse=response>0 ? fmin(impulse,m*limit/response) : 0.;
                            }
                            if (impulse>0)
                                impulse=packingSafePressure<false>
                                (
                                    s,i,donor,ugkwp::particleResidentStepDt(s,requestedDt),
                                    entry<0 ? -1 : p,nullptr,impulse,m,
                                    local && bed.incoming!=m ? total : 0.,normal,normal,direct
                                );
                        }
                        else
                        {
                            auto& b=r.bed[target];
                            double x[1]={impulse};
                            if(!wave.wide || reducePackingRecipients(face,x))
                            {
                                resetTrial=atomicExch(&b.leader,tag)!=tag;
                                for(int a=0;a<3;++a)
                                    if(normal[a]!=0) atomicAdd(&b.predictor[a],x[0]*normal[a]);
                            }
                        }
                    }
                }
            }
            bool corners=false,isolated=false;
            if constexpr (Pressure)
            {
                if (count<=int(blockDim.x))
                {
                    const int contacts=__syncthreads_count(joint);
                    corners=contacts>0;
                    isolated=contacts==1;
                }
                else
                {
                    hasJoint|=joint;
                    if (base+stride>=count) corners=wave.any(hasJoint,r.bedWave,tag);
                    else wave.sync();
                }
            }
            else
            {
                const bool overlaps=wave.any(impulse>0 && r.bed[donor].incoming>0,r.bedWave,tag);
                if (impulse>0)
                {
                    const auto& b=r.bed[target];
                    const double total=b.mobile+b.fixed;
                    const double inv=b.mobile/(total*total+b.incoming*b.mobile);
                    double shift=0;
                    for (int a=0;a<3;++a) shift+=normal[a]*b.predictor[a];
                    impulse=m*fmax(0.,approach-inv*shift);
                }
                if (impulse>0)
                {
                    auto& b=r.bed[target];
                    double x[3]={impulse,impulse*impulse/m,impulse*approach};
                    if(!wave.wide || reducePackingRecipients(face,x))
                    {
                        outgoing=x[0];
                        atomicAdd(&b.trialNorm,x[1]);
                        atomicAdd(&b.trialWork,x[2]);
                        for(int a=0;a<3;++a) if(normal[a]!=0) atomicAdd(&b.trial[a],x[0]*normal[a]);
                    }
                }
                wave.sync();
                if (impulse>0 || resetTrial)
                {
                    auto& b=r.bed[target];
                    const double total=b.mobile+b.fixed;
                    const auto* j=b.trial;
                    const double net2=j[0]*j[0]+j[1]*j[1]+j[2]*j[2];
                    const double norm=b.trialNorm+net2*b.mobile/(total*total);
                    const double scale=norm>0 ? fmin(1.,b.trialWork/norm)*(overlaps ? 0.5 : 1.) : 0.;
                    impulse*=scale;
                    outgoing*=scale;
                    if(resetTrial)
                    {
                        atomicAdd(&b.fluctuationEnergy,scale*(b.trialWork-0.5*scale*norm));
                        for(int a=0;a<3;++a)
                        {
                            const double added=scale*j[a];
                            b.impulse[a]+=added;
                            if(added!=0) atomicAdd(&b.momentum[a],added*(b.mobile/total));
                            b.predictor[a]=0;
                        }
                    }
                }
            }
            if (impulse>0)
            {
                auto& bed=r.bed[target];
                auto& source=r.bed[donor];
                // An outward pressure contact is already counted among the
                // mobile bed parcels, including its share of fluctuation energy.
                const bool fresh=target!=donor && r.bucket[1+k]>=0;
                if (fresh)
                {
                    r.bucket[1+k]=~i;
                    addPackingMassGroup(&bed.incidentMass,target,s.pm[i]);
                }
                if constexpr (Pressure)
                {
                    double x[1]={impulse};
                    if(!wave.wide || reducePackingRecipients(face,x))
                    {
                        outgoing=x[0];
                        for(int a=0;a<3;++a) if(normal[a]!=0)
                        {
                            const double j=x[0]*normal[a];
                            atomicAdd(&bed.impulse[a],j);
                        }
                    }
                }
                if(source.incoming>0 && outgoing>0)
                    for(int a=0;a<3;++a) if(normal[a]!=0)
                        atomicAdd(&source.momentum[a],-outgoing*normal[a]);
                if constexpr (Pressure)
                {
                    if (target==donor && bed.incoming==m) packingOwnRecoil(bed,i,normal,impulse);
                    invalidatePackingPrediction(s,i,donor);
                }
                const double dv=impulse/m*direct;
                s.pux[i]-=dv*normal[0]; s.puy[i]-=dv*normal[1]; s.puz[i]-=dv*normal[2];
                s.puxOld[i]-=dv*normal[0]; s.puyOld[i]-=dv*normal[1]; s.puzOld[i]-=dv*normal[2];
                changed=true;
            }
            if constexpr (Pressure) wave.sync();
            else
            {
                if (base+stride>=count) changed=wave.any(changed,r.bedSweep,sweep+1);
                else wave.sync();
                if(resetTrial)
                {
                    auto& b=r.bed[target];
                    b.trial[0]=b.trial[1]=b.trial[2]=b.trialNorm=b.trialWork=0;
                }
            }
            if (impulse>0)
            {
                auto& bed=r.bed[target];
                auto& source=r.bed[donor];
                const double total=bed.mobile+bed.fixed;
                const double halfKick=0.5*impulse/m;
                double shift=0,shared=0;
                if (source.incoming>0)
                {
                    shift=(packingNormalImpulse(source,normal)-priorSource)/(source.mobile+source.fixed);
                    shared=fmin(0.,shift+halfKick);
                    if (shared<0)
                    {
                        double y[1]={impulse*shared};
                        if (!wave.wide || reducePackingRecipients(Pressure ? donor : face,y))
                        {
                            atomicAdd(&source.fluctuationEnergy,y[0]);
                            if constexpr (!Pressure) atomicAdd(&bed.fluctuationEnergy,-y[0]);
                        }
                    }
                }
                if constexpr (Pressure)
                {
                    const double bedShift=(packingNormalImpulse(bed,normal)+priorBed)*bed.mobile/(total*total);
                    double x[1]={impulse*(approach-halfKick-0.5*bedShift+shift-shared)};
                    if (!wave.wide || reducePackingRecipients(target,x)) atomicAdd(&bed.fluctuationEnergy,x[0]);
                }
                else if (outgoing>0 && shift!=0) atomicAdd(&bed.fluctuationEnergy,outgoing*shift);
            }
            if constexpr (Pressure) if(corners)
            {
                if (isolated)
                {
                    if (count>1) wave.sync();
                    if (joint)
                    {
                        r.bucket[1+k]=i;
                        solveJointPackingPressure(s,i,ugkwp::particleResidentStepDt(s,requestedDt),entry<0);
                    }
                }
                else
                {
                    if (tid==0) r.queue[0]=0;
                    wave.sync();
                    solveJointPackingComponents(s,count,requestedDt,wave);
                }
            }
        }
        if constexpr (!Pressure) { if (!changed) break; }
    }
    wave.sync();
    for (int k=tid;k<count;k+=stride)
    {
        const int entry=r.bucket[1+k];
        if (entry>=0) continue;
        const int i=~entry;
        r.bucket[1+k]=i;
        const int p=Pressure ? r.crossings[1+i] : r.next[i];
        s.pTheta[i]+=packingBedThetaIncrement(r.bed[s.cellFaceNeighbor[p]]);
    }
}

template<bool Pressure>
__global__ void applyPackingBedKernel(DeviceState* sp)
{
    auto& s=*sp;
    auto& r=s.reception;
    if (!*r.bedActive) return;
    __shared__ BlockKeySums<1> removed;
    if constexpr (Pressure) removed.clear();
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
    {
        if (s.pStatus[i]!=1) continue;
#if GPU_OPERATOR_THERMAL
        if (s.pStuck[i]!=0) continue;
#endif
        const int c=s.pCellId[i];
        if (c<0 || c>=s.nCells) continue;
        const auto& b=r.bed[c];
        if (!((Pressure ? b.incoming : b.incidentMass)>0)) continue;
        s.pTheta[i]+=packingBedThetaIncrement(b);
        const double total=b.mobile+b.fixed;
        const bool applied=Pressure && b.leader==i+1;
        const double dx=(b.impulse[0]-(applied ? b.predictor[0] : 0.))/total;
        const double dy=(b.impulse[1]-(applied ? b.predictor[1] : 0.))/total;
        const double dz=(b.impulse[2]-(applied ? b.predictor[2] : 0.))/total;
        if (dx==0 && dy==0 && dz==0) continue;
        if constexpr (Pressure)
            invalidatePackingPrediction(s,i,c,[&](int cell,double m)
            {
                double x[1]={m};
                if (reducePackingRecipients(cell,x) && !removed.add(cell,x)) atomicAdd(r.mass+cell,x[0]);
            });
        s.pux[i]+=dx; s.puy[i]+=dy; s.puz[i]+=dz;
        s.puxOld[i]+=dx; s.puyOld[i]+=dy; s.puzOld[i]+=dz;
    }
    if constexpr (Pressure) removed.flush([&](int c,const double* x) { atomicAdd(r.mass+c,x[0]); });
}

__global__ void advancePackingBedKernel(DeviceState* sp)
{
    auto& s=*sp;
    const auto& r=s.reception;
    const int count=*r.bedActive;
    for (int k=blockIdx.x*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.x)
    {
        const int i=r.bucket[1+k], p=r.next[i], c=s.pCellId[i];
        const double dt=r.bedRemaining[i];
        if (!(dt>0)) continue;
        const double nx=s.planeNx[p], ny=s.planeNy[p], nz=s.planeNz[p];
        const double vx=s.pux[i], vy=s.puy[i], vz=s.puz[i];
        const double outward=fmax(0.,vx*nx+vy*ny+vz*nz);
        const double dx=dt*(vx-outward*nx),dy=dt*(vy-outward*ny),dz=dt*(vz-outward*nz);
        const double x=s.px[i], y=s.py[i], z=s.pz[i];
        int other=-1;
        GPU_OPERATOR_GEOMETRY t=1;
        segmentEndpointInside(s,c,x,y,z,x+dx,y+dy,z+dz,other,t);
        if (other>=0) t*=1.-1.e-9;
        const double a=x+t*dx, b=y+t*dy, d=z+t*dz;
        if (pointInsideCell(s,c,a,b,d))
        {
            s.px[i]=a; s.py[i]=b; s.pz[i]=d;
        }
    }
}

__global__ void clearPackingBedKernel(DeviceState* sp)
{
    auto& s=*sp;
    auto& r=s.reception;
    if (!*r.bedActive) return;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c<s.nCells && r.bed[c].incoming>0)
    {
        auto& b=r.bed[c];
        if (b.fixed>0)
            for (int a=0;a<3;++a)
                r.bedWallImpulse[3*size_t(c)+a]+=b.impulse[a]*b.fixed/(b.mobile+b.fixed);
        b=ugkp::PackingBedCell{};
    }
}

__global__ void closePackingBedKernel(DeviceState* sp)
{
    if (!blockIdx.x && !threadIdx.x) *sp->reception.bedActive=0;
}

template<bool Pressure=false>
inline cudaError_t settlePackingBed(DeviceState* s,cudaStream_t stream,GpuTime requestedDt=0)
{
    if (!s->reception.bedActive || s->particleWorkGrid<=0) return cudaSuccess;
    const int block=s->particleBlockThreads, cellGrid=(s->nCells+block-1)/block;
    measurePackingBedKernel<<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
    auto e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    void* args[]={&s->deviceState,&requestedDt};
    e=cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(solvePackingBedKernel<Pressure>),
        dim3(s->reception.bedGrid[Pressure]),dim3(packingBedThreads),args,0,stream);
    if (e!=cudaSuccess) return e;
    applyPackingBedKernel<Pressure><<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
    e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    if constexpr (!Pressure)
    {
        advancePackingBedKernel<<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
        e=cudaGetLastError();
        if (e!=cudaSuccess) return e;
    }
    clearPackingBedKernel<<<cellGrid,block,0,stream>>>(s->deviceState);
    e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    closePackingBedKernel<<<1,1,0,stream>>>(s->deviceState);
    return cudaGetLastError();
}

__device__ inline bool reservePackingInlet(DeviceState& s,int c,double mass)
{
    return !s.reception.mass || modifyPackingMass(s.reception.mass+c,mass,packingMassLimit(s,c));
}

__device__ inline void cancelPackingInlet(DeviceState& s,int c,double mass)
{
    if (s.reception.mass) modifyPackingMass(s.reception.mass+c,-mass,std::numeric_limits<double>::infinity());
}

template<bool Project>
__global__ void clearPackingReception(DeviceState* sp)
{
    auto& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c<s.nCells)
    {
        if (!Project || !s.reception.exactFlightMassReady) s.reception.mass[c]=0;
        s.reception.queue[1+s.nCells+c]=0;
        s.reception.arrivals[c]=0;
        if constexpr (!Project)
        {
            if (!c)
            {
                s.reception.freeFlightsReady=false;
                s.reception.exactFlightMassReady=false;
            }
        }
        if constexpr (Project)
        {
            s.reception.credit[c]=0;
            if (c==0)
            {
                s.reception.largestReceiver=0;
                s.reception.queue[0]=0;
                if constexpr (splitPackingFlightPreview)
                {
                    auto& r=s.reception;
                    r.pendingTracking=r.exactFlightMassReady && !r.flightInventoryRequired
                        && !r.deferInteriorFlight ? r.crossings[0] : -1;
                }
                s.reception.crossings[0]=0;
                s.reception.bucket[0]=0;
            }
        }
    }
    if constexpr (Project)
    {
        const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
        // Projection only changes velocities. Its mass-grid certificate is
        // still valid when the actual receiving inventory is constructed.
        if (!s.reception.freeFlightsReady)
            measurePackingMassGrid(s,n);
    }
}

__global__ void markPackingInlets(DeviceState* sp)
{
    auto& s=*sp;
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j<s.nBoundarySources)
    {
        const int c=s.sourceCell[j];
        if (c>=0 && c<s.nCells) atomicExch(s.reception.arrivals+c,j+1);
    }
}

// Native FP64 scatter avoids serial CAS retries at dense receivers. Each
// downward rounding loses less than one ulp of the final positive sum.
// Count only those additions and seal the upper bound before any decisions.
__device__ __forceinline__ void addPackingUpperBound(DeviceState& s,int c,double sum)
{
    const double old=atomicAdd(s.reception.mass+c,sum);
    if (__dadd_ru(old,sum)!=__dadd_rn(old,sum)) atomicAdd(s.reception.queue+1+s.nCells+c,1);
}

__device__ inline void addPackingInventory(DeviceState& s,int i,int c,bool exact,bool alreadyCounted)
{
    const double m=packingMassAsDouble(s.pm[i]);
    if (!(m>0) || !isfinite(m))
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics,makeRecord(Code::InvalidPhysicalState,39613,39,0,
            EntityKind::Particle,i,c,m));
        return;
    }
    // Unchanged flights still undergo the same physical-mass validation.
    if (alreadyCounted) return;
    if (exact) { addCertifiedPackingMass(s.reception.mass,c,s.pm[i],s.reception.massGridLow); return; }
    const double sum=groupedPackingMass(c,s.pm[i]);
    if (!(sum>0)) return;
    addPackingUpperBound(s,c,sum);
}

__device__ inline void admitPackingCrossing(ugkp::PackingReception& r,int i,int destination)
{
    r.next[i]=destination;
    const unsigned active=__activemask();
    const unsigned peers=__match_any_sync(active,destination);
    if (int(threadIdx.x%warpSize)==__ffs(peers)-1) atomicAdd(r.arrivals+destination,__popc(peers));
    appendPackingFlight(r.crossings,i);
}

__device__ __forceinline__ void inventoryPackingInletCells(DeviceState& s)
{
    const unsigned sources=s.nBoundarySources;
    const unsigned first=blockIdx.x%sources;
    const unsigned stripe=blockIdx.x/sources;
    const unsigned blocks=gridDim.x/sources+unsigned(first<gridDim.x%sources);
    for (unsigned j=first;j<sources;j+=gridDim.x)
    {
        const int c=s.sourceCell[j];
        if (c<0 || c>=s.nCells || s.reception.arrivals[c]!=int(j+1)) continue;
        const unsigned begin=s.preBaseCellOffset[c],end=s.preBaseCellOffset[c+1];
        const unsigned offset=begin+stripe*blockDim.x+threadIdx.x;
        if (offset>=end) continue;
        double sum=0.;
        for (unsigned pos=offset;pos<end;pos+=blocks*blockDim.x)
        {
            const int i=ugkp::particleBaseSlot(s,int(pos));
            const double m=packingMassAsDouble(s.pm[i]);
            if (!(m>0) || !isfinite(m))
            {
                addPackingInventory(s,i,c,false,false);
                continue;
            }
            sum=__dadd_ru(sum,m);
        }
        const unsigned active=__activemask();
        const int lane=threadIdx.x%warpSize, first=__ffs(active)-1;
        if (((active>>first)&((active>>first)+1u))==0)
        {
            const int size=__popc(active);
            for (int step=1;step<size;step*=2)
            {
                const double other=__shfl_down_sync(active,sum,step);
                if (lane-first+step<size) sum=__dadd_ru(sum,other);
            }
            if (lane!=first) continue;
        }
        if (sum>0) addPackingUpperBound(s,c,sum);
    }
}

template<bool Project>
__global__ void inventoryPackingFlights(DeviceState* sp,GPU_OPERATOR_TIME requestedDt)
{
    auto& s=*sp;
    if constexpr (Project)
        if (s.reception.exactFlightMassReady && !s.reception.flightInventoryRequired) return;
    const int n=clampRange(*s.particleCountDevice,0,s.particleCapacity);
    if constexpr (!Project)
    {
        if (s.csrCellLocalPathEnabled && s.preBaseDirectoryReady && *s.preBaseParticleCountDevice==n)
        {
            inventoryPackingInletCells(s);
            return;
        }
    }
    const bool exact=Project && packingMassGridExact(s.reception.massGridLow,s.reception.massGridHigh,n);
    const auto dt=ugkwp::particleResidentStepDt(s,requestedDt);
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=blockDim.x*gridDim.x)
    {
        if (s.pStatus[i]!=1) continue;
        const int c=s.pCellId[i];
        if (c<0 || c>=s.nCells) continue;
        if constexpr (!Project)
            if (!s.reception.arrivals[c]) continue;
        int destination=c;
        bool alreadyCounted=false;
        if constexpr (Project)
        {
            const int cached=s.reception.freeFlightsReady
                ? s.reception.next[i] : ugkp::PackingReception::retrace;
            alreadyCounted=s.reception.exactFlightMassReady && cached!=ugkp::PackingReception::retrace;
            const int flight=cached==ugkp::PackingReception::retrace
                ? trackOneParticleLocalFaceWalk<true>(s,i,dt) : cached;
            const bool inside=flight==ugkp::PackingReception::insideDonor;
            destination=inside ? c : flight;
            if (cached!=ugkp::PackingReception::insideDonor)
                s.reception.next[i]=inside ? ugkp::PackingReception::insideDonor : -1;
            if (destination<0) continue;
            if (destination!=c) admitPackingCrossing(s.reception,i,destination);
        }
        addPackingInventory(s,i,destination,exact,alreadyCounted);
    }
}

__device__ inline void reservePackingArrivals(DeviceState& s,int c)
{
    auto& r=s.reception;
    const int lane=threadIdx.x%warpSize;
    const int valid=min(warpSize,s.nCells-(c-lane));
    const unsigned mask=0xffffffffu>>(warpSize-valid);
    const int count=r.arrivals[c];
    int sum=count;
    for (int step=1;step<warpSize;step*=2)
    {
        const int other=__shfl_up_sync(mask,sum,step);
        if (lane>=step) sum+=other;
    }
    int base=0;
    if (lane==valid-1 && sum) base=atomicAdd(r.bucket,sum);
    base=__shfl_sync(mask,base,valid-1);
    const int end=count ? 1+base+sum : 0;
    r.arrivals[c]=end;
    r.bucketEnd[c]=end;
}

template<bool Project>
__global__ void sealPackingInventory(DeviceState* sp)
{
    auto& s=*sp;
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if (c>=s.nCells) return;
    int arriving=0;
    if constexpr (Project)
    {
        arriving=s.reception.arrivals[c];
        reservePackingArrivals(s,c);
        if (!c)
        {
            auto& r=s.reception;
            r.massGridLow=2048;
            r.massGridHigh=-2048;
            if (s.csrCellLocalPathEnabled && !r.massPatternChecked)
            {
                r.injectionMassOnly=!r.massMismatch && s.injectionParcelMass>=std::numeric_limits<GPU_OPERATOR_REAL>::min()
                    && isfinite(s.injectionParcelMass);
                r.massPatternChecked=true;
            }
        }
    }
    int& flag=s.reception.queue[1+s.nCells+c];
    const double sum=s.reception.mass[c];
    if (!isfinite(sum))
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics,makeRecord(Code::NonFinite,39614,39,0,EntityKind::Cell,c,-1,sum));
        return;
    }
    if (flag)
    {
        const double ulp=nextafter(sum,std::numeric_limits<double>::infinity())-sum;
        s.reception.mass[c]=__dadd_ru(sum,__dmul_ru(double(flag),ulp));
    }
    flag=0;
    if constexpr (!Project) return;
    if (!s.reception.bucketEnd[c] || s.reception.mass[c]<=packingMassLimit(s,c)) return;
    atomicMax(&s.reception.largestReceiver,arriving);
    s.reception.queue[1+s.nCells+c]=1;
    s.reception.queue[1+atomicAdd(s.reception.queue,1)]=c;
}

// All unconstrained flights are initially admitted, including counterflow
// between full cells. A veto returns the whole parcel to its original cell,
// which can in turn require another veto. Only queued receivers are visited;
// each flight can be revoked once, providing a finite bound without a cutoff.
constexpr int packingSelectBits=ugkp::PackingReception::selectBits;
constexpr int packingSelectBins=1<<packingSelectBits;
constexpr int packingPriorityBits=32;

__device__ __forceinline__ unsigned long long packingPriorityEpoch(const DeviceState& s)
{
    const double end=ugkwp::particleResidentEndTime(s,0.0);
    return mixSeed(s.rngSeed^0x6a09e667f3bcc909ULL^static_cast<unsigned long long>(__double_as_longlong(end)))
        ^mixSeed(s.particleResidentInterval.packingSalt+0xbb67ae8584caa73bULL);
}

__device__ __forceinline__ unsigned long long packingArrivalPriority(const DeviceState& s,int i,unsigned long long epoch)
{
    return mixSeed(s.pOrigId[i]^epoch)>>(64-packingPriorityBits);
}

__global__ void bucketPackingArrivals(DeviceState* sp)
{
    auto& r=sp->reception;
    if (!r.queue[0]) return;
    const int count=r.crossings[0];
    for (int k=blockIdx.x*blockDim.x+threadIdx.x;k<count;k+=blockDim.x*gridDim.x)
    {
        const int i=r.crossings[1+k];
        const int destination=r.next[i];
        const unsigned peers=__match_any_sync(__activemask(),destination);
        const int lane=threadIdx.x%warpSize, leader=__ffs(peers)-1;
        int top=0;
        if (lane==leader) top=atomicSub(r.arrivals+destination,__popc(peers));
        top=__shfl_sync(peers,top,leader);
        r.bucket[top-1-__popc(peers&((1u<<lane)-1u))]=i;
    }
}

template<bool Up=false,class Real>
__device__ inline unsigned long long packingMassUnits(Real mass,int scale)
{
    unsigned long long significand;
    int unit;
    if constexpr (sizeof(Real)==sizeof(float))
    {
        const unsigned bits=__float_as_uint(mass);
        const int e=int(bits>>23);
        significand=(bits&0x7fffffu)|(e ? 0x800000u : 0u);
        unit=e ? e-150 : -149;
    }
    else
    {
        const auto bits=static_cast<unsigned long long>(__double_as_longlong(mass));
        const int e=int(bits>>52);
        significand=(bits&0xfffffffffffffULL)|(e ? 0x10000000000000ULL : 0ULL);
        unit=e ? e-1075 : -1074;
    }
    const int shift=unit-scale;
    if (shift>=0) return significand<<shift;
    const unsigned long long units=shift>-64 ? significand>>-shift : 0ULL;
    if constexpr (Up)
        return units+((shift>-64 ? significand&((1ULL<<-shift)-1ULL) : significand)!=0ULL);
    return units;
}

__device__ inline bool packingReceiverFits(double mass,unsigned long long units,double unit,double limit)
{
    return __dsub_ru(mass,__dmul_rd(__ull2double_rd(units),unit))<=limit;
}

__device__ inline void addPackingSelectBin(unsigned long long* bins,int bin,unsigned long long units)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned peers=__match_any_sync(__activemask(),bin);
    const unsigned low=__reduce_add_sync(peers,unsigned(units&0x1fffffu));
    const unsigned middle=__reduce_add_sync(peers,unsigned((units>>21)&0x1fffffu));
    const unsigned high=__reduce_add_sync(peers,unsigned(units>>42));
    if (int(threadIdx.x%warpSize)==__ffs(peers)-1)
        atomicAdd(bins+bin,(static_cast<unsigned long long>(high)<<42)
            +(static_cast<unsigned long long>(middle)<<21)+low);
#else
    atomicAdd(bins+bin,units);
#endif
}

__device__ inline void creditPackingDonor(DeviceState& s,int donor,double credit,int* pending,int* onQueue,int& count)
{
    double received;
    if (modifyPackingMass(s.reception.mass+donor,credit,std::numeric_limits<double>::infinity(),&received)
        && received>packingMassLimit(s,donor) && !atomicExch(onQueue+donor,1))
        pending[atomicAdd(&count,1)]=donor;
}

// All unconstrained flights are initially admitted, including counterflow
// between full cells. A veto returns the whole parcel to its original cell,
// which can in turn require another veto. Only queued receivers are visited;
// each flight can be revoked once, providing a finite bound without a cutoff.
__global__ void resolvePackingReceivers(DeviceState* sp)
{
    auto& s=*sp;
    auto& r=s.reception;
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    if (!tid)
    {
        r.freeFlightsReady=false;
        r.exactFlightMassReady=false;
    }
    if (!r.queue[0]) return;
    const int singleLimit=2*int(blockDim.x);
    const PackingWave team{gridDim.x>1 && r.largestReceiver>singleLimit};
    if (!team.wide && blockIdx.x) return;
    int* pending=r.queue+1;
    int* onQueue=pending+s.nCells;
    constexpr int top=packingPriorityBits-packingSelectBits;
    static_assert(packingPriorityBits<=32);
    const unsigned long long epoch=packingPriorityEpoch(s);
    const int lane=threadIdx.x%warpSize;
    __shared__ unsigned long long warpSums[packingSelectBins/32],local[packingSelectBins];
    __shared__ ugkp::PackingSelection single;
    __shared__ unsigned int lowestKey[packingSelectBins],highestKey[packingSelectBins];
    auto& requests=team.wide ? r.selection : single;
    if (!tid) requests.count=r.queue[0];
    if (team.wide && tid<packingSelectBins && tid>=s.nCells) r.credit[tid]=0;
    for (;;)
    {
        if (!tid)
        {
            requests.receiver=requests.count ? pending[--requests.count] : -1;
            if (requests.receiver>=0)
            {
                onQueue[requests.receiver]=0;
                requests.held=__longlong_as_double(atomicCAS(reinterpret_cast<unsigned long long*>(r.mass+requests.receiver),0ULL,0ULL));
            }
            requests.above=0;
            requests.threshold=0;
            if (team.wide)
            {
                single.threshold=0;
                single.above=0;
            }
        }
        team.sync();
        const int c=requests.receiver;
        if (c<0) return;
        const int begin=r.arrivals[c],end=r.bucketEnd[c];
        const double mass=requests.held,limit=packingMassLimit(s,c);
        if (!(mass>limit) || begin==end)
        {
            team.sync();
            continue;
        }
        const PackingWave wave{team.wide && end-begin>singleLimit};
        if (wave.wide || !blockIdx.x)
        {
            const int stride=wave.wide ? int(gridDim.x*blockDim.x) : int(blockDim.x);
            auto& q=wave.wide ? requests : single;
            auto* bins=wave.wide ? r.credit : local;
            const int scale=ilogb(mass)-61;
            const double unit=ldexp(1.0,scale);
            for (int shift=top;;shift-=packingSelectBits)
            {
                if (!wave.wide)
                {
                    bins[tid]=0;
                    lowestKey[tid]=0xffffffffu;
                    highestKey[tid]=0;
                    __syncthreads();
                }
                const auto range=q.threshold>>(shift+packingSelectBits);
                for (long long k=begin+static_cast<long long>(tid);k<end;k+=stride)
                {
                    const int i=r.bucket[k];
                    if (r.next[i]==ugkp::PackingReception::denied) continue;
                    const auto key=packingArrivalPriority(s,i,epoch);
                    if (key>>(shift+packingSelectBits)!=range) continue;
                    const int bin=int(key>>shift)&(packingSelectBins-1);
                    addPackingSelectBin(bins,bin,packingMassUnits(s.pm[i],scale));
                    if (!wave.wide && shift)
                    {
                        atomicMin(lowestKey+bin,static_cast<unsigned>(key));
                        atomicMax(highestKey+bin,static_cast<unsigned>(key));
                    }
                }
                wave.sync();
                if (!blockIdx.x)
                {
                    unsigned long long item=0,suffix=0;
                    if (tid<packingSelectBins)
                    {
                        item=suffix=bins[tid];
                        if (wave.wide) bins[tid]=0;
                        for (int step=1;step<warpSize;step*=2)
                        {
                            const unsigned long long other=__shfl_down_sync(0xffffffffu,suffix,step);
                            if (lane+step<warpSize) suffix+=other;
                        }
                        if (!lane) warpSums[tid/warpSize]=suffix;
                    }
                    __syncthreads();
                    bool fits=false;
                    if (tid<packingSelectBins)
                    {
                        for (int w=tid/warpSize+1;w<packingSelectBins/warpSize;++w) suffix+=warpSums[w];
                        fits=packingReceiverFits(mass,q.above+suffix,unit,limit);
                    }
                    const int accepted=__syncthreads_count(fits);
                    if (tid==max(accepted,1)-1)
                    {
                        q.chosen=q.above+suffix;
                        q.done=!accepted;
                        if (accepted)
                        {
                            q.threshold|=static_cast<unsigned long long>(accepted-1)<<shift;
                            q.above+=suffix-item;
                            if (!wave.wide && shift)
                            {
                                const unsigned lower=lowestKey[tid],upper=highestKey[tid];
                                if (lower==upper)
                                {
                                    q.threshold=upper;
                                    q.done=true;
                                }
                            }
                        }
                    }
                }
                wave.sync();
                if (q.done || !shift) break;
            }
            const unsigned long long cut=q.threshold;
            for (long long k=begin+static_cast<long long>(tid);k<end;k+=stride)
            {
                const int i=r.bucket[k];
                if (r.next[i]==ugkp::PackingReception::denied || packingArrivalPriority(s,i,epoch)<cut) continue;
                r.crossings[1+i]=c;
                r.next[i]=ugkp::PackingReception::denied;
                addPackingSelectBin(r.credit,s.pCellId[i],packingMassUnits<true>(s.pm[i],scale));
            }
            wave.sync();
            for (long long k=begin+static_cast<long long>(tid);k<end;k+=stride)
            {
                const int i=r.bucket[k];
                if (packingArrivalPriority(s,i,epoch)<cut) continue;
                const int donor=s.pCellId[i];
                if (!particleGroupLeader(donor)) continue;
                const unsigned long long units=atomicExch(r.credit+donor,0ULL);
                if (units)
                    creditPackingDonor(s,donor,__dmul_ru(__ull2double_ru(units),unit),pending,onQueue,requests.count);
            }
            if (!tid)
                modifyPackingMass(r.mass+c,-__dmul_rd(__ull2double_rd(q.chosen),unit),
                    std::numeric_limits<double>::infinity());
        }
        team.sync();
    }
}

template<bool Project>
inline cudaError_t preparePackingReception(DeviceState* s,GPU_OPERATOR_TIME dt,cudaStream_t stream)
{
    if (!s->reception.mass || s->particleWorkGrid<=0) return cudaSuccess;
    const int block=s->particleBlockThreads, grid=(s->nCells+block-1)/block;
    const int clearGrid=Project && s->particleWorkGrid>grid ? s->particleWorkGrid : grid;
    clearPackingReception<Project><<<clearGrid,block,0,stream>>>(s->deviceState);
    auto e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    if constexpr (!Project)
    {
        if (!s->nBoundarySources) return cudaSuccess;
        const int inletGrid=(s->nBoundarySources+block-1)/block;
        markPackingInlets<<<inletGrid,block,0,stream>>>(s->deviceState);
        e=cudaGetLastError();
        if (e!=cudaSuccess) return e;
    }
    inventoryPackingFlights<Project><<<s->particleWorkGrid,block,0,stream>>>(s->deviceState,dt);
    e=cudaGetLastError();
    if (e!=cudaSuccess) return e;
    sealPackingInventory<Project><<<grid,block,0,stream>>>(s->deviceState);
    e=cudaGetLastError();
    if constexpr (Project)
    {
        if (e!=cudaSuccess) return e;
        bucketPackingArrivals<<<s->particleWorkGrid,block,0,stream>>>(s->deviceState);
        e=cudaGetLastError();
        if (e!=cudaSuccess) return e;
        void* args[]={&s->deviceState};
        e=cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(resolvePackingReceivers),
            dim3(s->reception.resolveGrid),dim3(packingSelectBins),args,0,stream);
    }
    return e;
}
