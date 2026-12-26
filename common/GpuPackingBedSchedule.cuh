#pragma once
#include "GpuPackingBedJoint.cuh"
#include "ParticleBaseSlot.H"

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

template<bool Pressure>
__global__ void solvePackingBedKernel(DeviceState* sp,GpuTime requestedDt)
{
    auto& s=*sp;
    auto& r=s.reception;
    const int count=*r.bedActive;
    if (!count) return;
    const auto wave=GpuCooperativeWave::select(count,(Pressure ? 1 : 2)*packingBedThreads);
    if (!wave.participates()) return;
    const int stride=wave.stride();
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int maxSweeps=Pressure ? 1 : 16;
    int tag=0;
    for (int sweep=0;sweep<maxSweeps;++sweep)
    {
        bool changed=false;
        bool someJoint=false,someSingle=false;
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
            double invOwn=0,invMass=0,kick=0;
            GpuReal oldX=0,oldY=0,oldZ=0;
            constexpr bool wideMass=sizeof(*s.pm)>sizeof(float);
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
                    invOwn=own>0 ? 1./own : 0.;
                    const double invTotal=1./total;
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
                            invMass=1./m;
                            oldX=s.puxOld[i]; oldY=s.puyOld[i]; oldZ=s.puzOld[i];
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
                    someSingle=contacts!=count;
                }
                else
                {
                    // Multi-batch solves only need the two presence flags.
                    someJoint|=joint;
                    someSingle|=k<count && !joint;
                    if (base+stride>=count) corners=wave.any(someJoint,r.bedWave,tag);
                    else wave.sync();
                }
            }
            else
            {
                const bool coupled=wave.any(impulse>0 && r.bed[donor].incoming>0,r.bedWave,tag);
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
                    const double squared=impulse*impulse;
                    const double norm=wideMass && !isfinite(invMass) ? squared/m : squared*invMass;
                    double x[3]={impulse,norm,impulse*approach};
                    if(!wave.wide || reducePackingRecipients(face,x))
                    {
                        outgoing=x[0];
                        atomicAdd(&b.trialNorm,x[1]);
                        atomicAdd(&b.trialWork,x[2]);
                        for(int a=0;a<3;++a) if(normal[a]!=0) atomicAdd(&b.trial[a],x[0]*normal[a]);
                    }
                }
                wave.sync();
                const bool initialSplit=coupled && sweep==0 && count>stride;
                if (coupled && !initialSplit)
                {
                    if (outgoing>0 && r.bed[donor].incoming>0)
                    {
                        auto& source=r.bed[donor];
                        const auto* j=source.trial;
                        if (normal[0]*j[0]+normal[1]*j[1]+normal[2]*j[2]<0)
                        {
                            atomicExch(&source.opposingWave,tag);
                            atomicExch(&r.bed[target].opposingWave,tag);
                        }
                    }
                    wave.sync();
                }
                if (impulse>0 || resetTrial)
                {
                    auto& b=r.bed[target];
                    const double total=b.mobile+b.fixed;
                    const auto* j=b.trial;
                    const double net2=j[0]*j[0]+j[1]*j[1]+j[2]*j[2];
                    const double norm=b.trialNorm+net2*b.mobile/(total*total);
                    const double damping=initialSplit || b.opposingWave==tag ? 0.5 : 1.;
                    const double scale=norm>0 ? fmin(1.,b.trialWork/norm)*damping : 0.;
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
                if constexpr (Pressure)
                {
                    oldX=s.puxOld[i]; oldY=s.puyOld[i]; oldZ=s.puzOld[i];
                    kick=impulse/m*direct;
                }
                else kick=wideMass && !isfinite(invMass) ? impulse/m : impulse*invMass;
                s.pux[i]-=kick*normal[0]; s.puy[i]-=kick*normal[1]; s.puz[i]-=kick*normal[2];
                s.puxOld[i]=oldX-kick*normal[0]; s.puyOld[i]=oldY-kick*normal[1]; s.puzOld[i]=oldZ-kick*normal[2];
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
                const double halfKick=Pressure ? 0.5*impulse/m : 0.5*kick;
                double shift=0,shared=0;
                if (source.incoming>0)
                {
                    const double delta=packingNormalImpulse(source,normal)-priorSource;
                    shift=Pressure || (wideMass && !isfinite(invOwn))
                        ? delta/(source.mobile+source.fixed) : delta*invOwn;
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
                    if (tid==0) *jointPackingScratch(r).count=r.bedWave=0;
                    // Vote at the scratch reset barrier. Retry passes use positive tags.
                    const bool mixed=wave.any(someSingle,r.bedSweep,-1);
                    int* active=r.bucket+1;
                    int size=count;
                    if (mixed && count>int(blockDim.x))
                    {
                        active=ugkp::particleSlotScratch(s);
                        for (long long q=tid;q<count;q+=stride)
                        {
                            const int signedId=r.bucket[1+q],id=jointParcel(signedId);
                            if (!needsJointPressure(s,id,r.bedRemaining[id])) continue;
                            const int slot=GpuTaskCursor{&r.bedWave}.reserveLane(__activemask());
                            active[slot]=signedId;
                            if (signedId<0) r.bucket[1+q]=id;
                        }
                        wave.sync();
                        size=r.bedWave;
                    }
                    const GpuCooperativeWave work{wave.wide && size>int(blockDim.x)};
                    if (work.participates())
                        solveJointPackingComponents(s,active,size,requestedDt,work,mixed && count<=int(blockDim.x));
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
