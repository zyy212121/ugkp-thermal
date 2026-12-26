#pragma once
#include "GpuPackingBedPhysics.cuh"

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

// Only live after projection and before parcel reception. The component
// list uses the first nCells entries following queue[0]. Bounds are positive
// double bit patterns in the per-cell credit buffer, suitable for atomicMin.
struct JointPackingScratch
{
    int *parent,*listed,*count,*cells;
    unsigned long long* bound;
};

__device__ __forceinline__ JointPackingScratch jointPackingScratch(const ugkp::PackingReception& r)
{
    return {r.arrivals,r.bucketEnd,r.queue,r.queue+1,r.credit};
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

__device__ inline int jointParcel(int entry)
{
    return entry<0 ? ~entry : entry;
}

__device__ __noinline__ JointPackingTask predictJointPressure(const DeviceState& s,int i,GpuTime dt,bool partial)
{
    const auto faces=jointFaces(s,i,dt);
    auto x=jointPressureTrial(s,i,faces);
    if (x.work>0) x.step=limitJointPressure(s,i,dt,faces,x,x.step,1.,x.local.j,false,partial);
    return {s.pCellId[i],faces,x};
}

__device__ __noinline__ void solveJointPackingComponents
(DeviceState& s,int* __restrict__ active,int count,GpuTime requestedDt,PackingWave wave,bool filter)
{
    auto& r=s.reception;
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    const int stride=wave.wide ? int(blockDim.x*gridDim.x) : int(blockDim.x);
    const auto dt=ugkwp::particleResidentStepDt(s,requestedDt);
    const auto scratch=jointPackingScratch(r);
    auto* parent=scratch.parent;
    auto* listed=scratch.listed;
    auto* cells=scratch.cells;
    auto* bound=scratch.bound;
    const auto parcelId=[&](long long k)
    {
        const int i=jointParcel(active[k]);
        return filter && !needsJointPressure(s,i,r.bedRemaining[i]) ? -1 : i;
    };
    for (long long k=tid;k<count;k+=stride)
    {
        const int i=parcelId(k);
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
        return k==tid ? first : predictJointPressure(s,i,dt,active[k]<0);
    };
    for (long long k=tid;k<count;k+=stride)
    {
        const int i=parcelId(k);
        if (i<0) continue;
        const auto task=predictJointPressure(s,i,dt,active[k]<0);
        if (k==tid) first=task;
        const int c=task.c,begin=s.cellPlaneStart[c],end=begin+s.cellPlaneCount[c];
        for (int p=begin-1;p<end;++p)
        {
            const int t=p<begin ? c : task.faces.target(s,c,p);
            if (t<0 || t>=s.nCells) continue;
            if (particleGroupLeader(t) && !atomicExch(listed+t,1))
                cells[GpuTaskCursor{scratch.count}.reserve()]=t;
            if (t!=c && particleGroupLeader(p)) joinPackingBeds(parent,c,t);
        }
        const auto& x=task.x;
        if (x.step>0)
            visitJointReactions(s,i,task.faces,x,[&](int t,const JointReaction& y)
            {
                double j[3]={x.step*y.j[0],x.step*y.j[1],x.step*y.j[2]};
                if (reducePackingRecipients(t,j,true))
                    for (int a=0;a<3;++a) atomicAdd(&r.bed[t].trial[a],j[a]);
            });
    }
    wave.sync();
    const int n=*scratch.count;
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
        const int i=parcelId(k);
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
        if (reducePackingRecipients(root,wq,true))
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
            const int i=parcelId(k);
            if (i<0) continue;
            const int root=jointRoot(parent,s.pCellId[i]);
            const double lambda=r.bed[root].trialWork;
            if (!(lambda>0)) continue;
            const auto task=parcel(k,i);
            const auto& x=task.x;
            if (!(x.mass>0)) continue;
            const double safe=limitJointPressure(s,i,dt,task.faces,x,lambda,x.step,r.bed[task.c].trial,true,active[k]<0);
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
        const int i=parcelId(k);
        if (i<0) continue;
        const auto task=parcel(k,i);
        const auto& x=task.x;
        const int root=jointRoot(parent,task.c);
        if (active[k]<0) active[k]=i;
        const double lambda=__longlong_as_double(bound[root]);
        const double step=lambda*x.step;
        if (!(step>0)) continue;
        const double share=step*(1.-0.5*lambda*r.bed[root].trialNorm);
        visitJointReactions(s,i,task.faces,x,[&](int t,const JointReaction& y)
        {
            double energy[1]={jointBedEnergy(s,i,t,x.mass,share*y.work)};
            if (reducePackingRecipients(t,energy,true)) atomicAdd(&r.bed[t].fluctuationEnergy,energy[0]);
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
