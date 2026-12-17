#pragma once
// Included in the thermal resident CUDA translation unit, after the cold-wall operator.
#include <cstdio>
using ContactPair=ugkp::gpu::CompensatedValue<GpuReal>;

#ifdef UGKP_DEVELOPMENT_PROBES
__device__ unsigned long long contactSweepStats[32];
#define UGKP_CONTACT_STAT(...) __VA_ARGS__
#else
#define UGKP_CONTACT_STAT(...)
#endif

__device__ GpuReal contactTemperatureError(GpuReal value,GpuReal physical){
    return std::fabs(value)/std::fmax(GpuReal(1),std::fabs(physical));
}

// Invert the same integral of rho Cp as the bulk FV solver. Use an offset from
// the last accepted cell temperature, so a small nonzero wall heat is retained.
enum class ContactInversion { closed, finiteLimit, inadmissible };

__device__ ContactInversion contactOwnerOffset(const ugkp::gpu::ParticleSolidContactPort& port,
    ContactPair base,GpuReal volume,ContactPair heat,GpuReal& offset,GpuReal& defectJ,GpuReal& limit){
    using namespace ugkp::gpu;
    ThermalPropertyStatus status;
    ContactPair iterate{offset,0};
    const auto initial=sampleThermalCaloric(port.tables,base,status);
    const auto initialCapacity=initial.density.times(initial.cp).times(volume);
    if(status.error!=ThermalPropertyError::None || !(initialCapacity.high>0)
        || !std::isfinite(heat.high)||!std::isfinite(heat.low))return ContactInversion::inadmissible;
    limit=port.absoluteEnergyTolerance+port.relativeEnergyTolerance*std::fabs(heat.high);
    defectJ=0;
    if(heat.high==0 && heat.low==0){offset=0;return ContactInversion::closed;}
    if(offset==0)iterate=heat.dividedBy(initialCapacity);
    auto absolute=base;absolute.add(iterate);
    if(!(absolute.high>0))iterate=base.times(GpuReal(-.5));
    for(int it=0;it<port.maximumIterations;++it){
        auto temp=base;temp.add(iterate);
        if(!(temp.high>0)||!std::isfinite(temp.high))return ContactInversion::inadmissible;
        const auto trial=sampleThermalCaloric(port.tables,temp,status);
        const auto storage=thermalIntegralOffsetPair(port.tables,port.knots,port.knotCount,base,iterate,status,&initial,&trial);
        const auto capacity=trial.density.times(trial.cp).times(volume);
        if(status.error!=ThermalPropertyError::None||!(capacity.high>0))return ContactInversion::inadmissible;
        const auto defect=storage.times(volume).minus(heat);
        const auto change=defect.dividedBy(capacity);
        defectJ=defect.high;
        offset=iterate.high;
        if(std::fabs(defectJ)<=limit && contactTemperatureError(change.high,temp.high)<=port.temperatureTolerance)
            return ContactInversion::closed;
        auto next=iterate.minus(change);absolute=base;absolute.add(next);
        if(!(absolute.high>0))next=iterate.minus(temp.times(GpuReal(.5)));
        if(next.high==iterate.high&&next.low==iterate.low)break;
        iterate=next;
    }
    if(heat.high<0){
        ThermalPropertyStatus lowerStatus;
        const auto atZero=thermalIntegralOffsetPair(port.tables,port.knots,port.knotCount,
            base,ContactPair{}.minus(base),lowerStatus).times(volume);
        if(lowerStatus.error==ThermalPropertyError::None && heat.less(atZero))
            return ContactInversion::inadmissible;
    }
    // The available temperature remains physically valid; iteration exhaustion
    // is reported as an accuracy warning by the caller.
    return ContactInversion::finiteLimit;
}

__device__ void contactDiagnostic(DeviceState& s,int face,bool physical,GpuReal value,GpuReal reference,int detail=0){
    using namespace ugkp::diagnostics;
    const auto record=makeRecord(physical?Code::InvalidPhysicalState:Code::AccuracyResidual,
        physical?36031:36032,0,detail,EntityKind::Face,face,0,value,reference);
    if(physical)recordFatal(s.diagnostics,record);else recordWarning(s.diagnostics,record);
}

enum class ContactParcelKind { mixed, lens, cold };

template<ContactParcelKind Kind=ContactParcelKind::mixed>
__device__ __forceinline__ GpuReal contactParcelWallHeat(DeviceState& s,int i,int lane,unsigned mask,GpuTime dt,
    GpuReal wall,GpuReal wallLow){
    const auto& link=s.particleSolidContact.links[i];
    if(Kind==ContactParcelKind::lens ||
        (Kind==ContactParcelKind::mixed && s.pStuck[i]==Foam::gpuThermal::particleWallMobile))
        return lane?GpuReal(0):particleWallLensHeatDevice<true>(s,i,link.face,link.gap,GpuReal(dt),wall);
    return coldWallParcelAtWall<true>(s,i,link.face,lane,mask,dt,wall,wallLow);
}

__device__ GpuReal contactFaceParcelHeat(DeviceState& s,int head,const int* index,int begin,int count,
    GpuTime dt,GpuReal wall,GpuReal wallLow,int* groupParcel,int& nextParcel,GpuReal* groupHeat){
    constexpr int width=8;
    const int lane=threadIdx.x%width,group=threadIdx.x/width,groups=blockDim.x/width;
    const unsigned mask=0xffu<<((threadIdx.x&31)/width*width);
    UGKP_CONTACT_STAT(if(!threadIdx.x)atomicAdd(&contactSweepStats[20],1ULL);)
    UGKP_CONTACT_STAT(unsigned long long sweptParcels=0,sweptBatches=0;)
    ContactPair sum,own;
    if(!index&&!threadIdx.x)nextParcel=head;
    __syncthreads();
    for(int round=0;;++round){
        int i=-1;
        if(index){
            const int slot=group+round*groups;
            if(slot>=count)break;
            i=index[begin+slot];
        }else{
            if(nextParcel<0)break;
            __syncthreads();
            if(!threadIdx.x){
                int p=nextParcel;
                for(int j=0;j<groups;++j){
                    groupParcel[j]=p;
                    if(p>=0)p=s.particleSolidContact.links[p].next;
                }
                nextParcel=p;
            }
            __syncthreads();
            i=groupParcel[group];
        }
        UGKP_CONTACT_STAT(if(!lane)++sweptBatches;)
        UGKP_CONTACT_STAT(if(i>=0&&!lane)++sweptParcels;)
        GpuReal q=0;
        if(i>=0)q=contactParcelWallHeat(s,i,lane,mask,dt,wall,wallLow);
        if(index){
            if(!lane)own.add(q);
        }else{
            if(!lane)groupHeat[group]=q;
            __syncthreads();
            if(!threadIdx.x)for(int j=0;j<groups;++j)sum.add(groupHeat[j]);
            __syncthreads();
        }
    }
    if(index){
        if(!lane){groupHeat[group]=own.high;groupHeat[groups+group]=own.low;}
        __syncthreads();
        if(!threadIdx.x)for(int j=0;j<groups;++j)sum.add(ContactPair{groupHeat[j],groupHeat[groups+j]});
    }
    UGKP_CONTACT_STAT(if(!lane){atomicAdd(&contactSweepStats[23],sweptParcels);atomicAdd(&contactSweepStats[24],sweptBatches);})
    return sum.high;
}

__device__ void foldParticleContactFace(DeviceState& s,int f){
    ugkp::gpu::foldContactLedger(s.particleWallDepositedEnergy,s.nFaces,f);
    ugkp::gpu::foldContactLedger(s.particleWallReflectedEnergy,s.nFaces,f);
}

template<bool Prescribed>
__global__ void exchangeParticleHeatWithSolidKernel(DeviceState* device,GpuTime requestedDt){
    DeviceState& s=*device;
    const auto& work=s.particleSolidContact;
    const auto& port=work.port;
    const int group=blockIdx.x;
    const int groupCount=Prescribed?work.rows:port.groups;
    if(group>=groupCount)return;
#ifdef UGKP_DEVELOPMENT_PROBES
    if(!threadIdx.x&&!group){
        const unsigned long long stamp=atomicAdd(&contactSweepStats[21],1ULL);
        if(!stamp)
            printf("CONTACT_GEOM groups=%d grid=%d block=%u rows=%d\n",
                groupCount,(int)gridDim.x,(unsigned)blockDim.x,(Prescribed?work.rows:port.groupOffsets[groupCount]));
        if(stamp==399||stamp==1999||stamp%10000==9999)
            printf("CONTACT_STATS launch=%llu faces=%llu sweeps=%llu parcels=%llu batches=%llu\n",
                stamp+1,contactSweepStats[16],contactSweepStats[20],contactSweepStats[23],contactSweepStats[24]);
    }
#endif
    const GpuTime dt=ugkwp::particleResidentStepDt(s,requestedDt);
    const int start=Prescribed?group:port.groupOffsets[group];
    const int end=Prescribed?group+1:port.groupOffsets[group+1];
    ContactPair base{};
    GpuReal volume=0;
    if constexpr(!Prescribed){
        const int cell=port.owners[port.boundaryFaces[port.groupRows[start]]];
        base={port.cellTemperature[cell],port.cellRemainder?port.cellRemainder[cell]:GpuReal(0)};
        volume=port.volume[cell];
    }
    const GpuReal anchor=base.high;
    extern __shared__ GpuReal groupHeat[];
    int* ids=reinterpret_cast<int*>(groupHeat+2*(blockDim.x/8));
    __shared__ int cursor,decision;
    __shared__ GpuReal wall,wallLow;
    ContactPair inventory;
    UGKP_CONTACT_STAT(unsigned long long blockWork=0;)
    const bool rowCsr=work.directoryLevel==1;
    if(!threadIdx.x){
        bool active=false;
        for(int j=start;j<end && !active;++j){
            const int row=Prescribed?group:port.groupRows[j];
            active=rowCsr?work.rowOffset[row+1]>work.rowOffset[row]:work.heads[row]>=0;
        }
        decision=active&&!ugkp::diagnostics::hasFatal(s.diagnostics)?0:1;
    }
    __syncthreads();
    if(decision)return;
    if(!Prescribed&&!threadIdx.x){
        for(int j=start;j<end;++j){
            const int row=Prescribed?group:port.groupRows[j];
            for(int p=s.wallEnergy.interfaceRowOffsets[row];p<s.wallEnergy.interfaceRowOffsets[row+1];++p){
                const int f=s.wallEnergy.enabledFaceIds[s.wallEnergy.interfaceSourceIndices[p]];
                inventory.add(s.wallEnergy.gasWallEnergy[f]);
                inventory.add(ugkp::gpu::contactLedgerValue(s.particleWallDepositedEnergy,s.nFaces,f));
                inventory.add(ugkp::gpu::contactLedgerValue(s.particleWallReflectedEnergy,s.nFaces,f));
            }
        }
    }
    for(int j=start;j<end;++j){
        const int row=Prescribed?group:port.groupRows[j];
        int head=-1,begin=0,count=0;
        if(rowCsr){
            begin=work.rowOffset[row];
            count=work.rowOffset[row+1]-begin;
            if(!count)continue;
        }else{
            head=work.heads[row];
            if(head<0)continue;
        }
        const int* index=rowCsr?work.parcelIndex:nullptr;
        const int exampleFace=work.links[rowCsr?work.parcelIndex[begin]:head].face;
        if(!threadIdx.x){
            if constexpr(Prescribed){
                wall=GpuReal(ugkwp::particleWallTemperature(s,exampleFace));
                wallLow=0;
                decision=wall>0 && std::isfinite(wall)?1:-1;
                if(decision<0)contactDiagnostic(s,exampleFace,true,wall,0,1);
            }else{
                GpuReal ownerOffset=0,defectJ=0,limit=0;
                const auto inversion=contactOwnerOffset(port,base,volume,inventory,ownerOffset,defectJ,limit);
                const bool valid=anchor>0 && volume>0 && inversion!=ContactInversion::inadmissible;
                if(inversion==ContactInversion::finiteLimit)contactDiagnostic(s,exampleFace,false,defectJ,limit,5);
                if(!valid)contactDiagnostic(s,exampleFace,true,anchor,inventory.high,1);
                UGKP_CONTACT_STAT(atomicAdd(&contactSweepStats[16],1ULL);)
                const auto value=base.shifted(ownerOffset);
                wall=value.high;wallLow=value.low;
                decision=valid?1:-1;
            }
        }
        __syncthreads();
        if(decision<0)return;
        UGKP_CONTACT_STAT(if(!threadIdx.x)blockWork+=static_cast<unsigned long long>(count);)
        const GpuReal actual=contactFaceParcelHeat(s,head,index,begin,count,dt,wall,wallLow,ids,cursor,groupHeat);
        if(!threadIdx.x){
            inventory.add(actual);
            if(!std::isfinite(actual))contactDiagnostic(s,exampleFace,true,actual,wall,7);
            if constexpr(Prescribed)foldParticleContactFace(s,exampleFace);
            else for(int q=s.wallEnergy.interfaceRowOffsets[row];q<s.wallEnergy.interfaceRowOffsets[row+1];++q){
                const int f=s.wallEnergy.enabledFaceIds[s.wallEnergy.interfaceSourceIndices[q]];
                foldParticleContactFace(s,f);
            }
        }
        __syncthreads();
        if(!rowCsr){
            if(!threadIdx.x)work.heads[row]=-1;
            __syncthreads();
        }
    }
#ifdef UGKP_DEVELOPMENT_PROBES
    if(!threadIdx.x&&rowCsr){
        const unsigned long long launch=contactSweepStats[26];
        if(launch==500||launch==1000||launch==1500||launch==2000)
            printf("CONTACT_LOAD launch=%llu group=%d work=%llu\n",launch,group,blockWork);
    }
#endif
}

__global__ void prepareExplicitContactWallKernel(DeviceState* device,int stage){
    DeviceState& s=*device;
    auto& work=s.particleSolidContact;
    const auto& port=work.port;
    const int group=blockIdx.x*blockDim.x+threadIdx.x;
    if(group>=port.groups)return;
    const int start=port.groupOffsets[group],end=port.groupOffsets[group+1];
    for(int j=start;j<end;++j)if(j-start!=stage)work.explicitRowState[port.groupRows[j]]=0;
    if(start+stage>=end)return;
    const int row=port.groupRows[start+stage];
    int state=0;
    if(work.heads[row]>=0&&!ugkp::diagnostics::hasFatal(s.diagnostics)){
        const int cell=port.owners[port.boundaryFaces[port.groupRows[start]]];
        const ContactPair base{port.cellTemperature[cell],port.cellRemainder?port.cellRemainder[cell]:GpuReal(0)};
        const GpuReal anchor=base.high;
        const GpuReal volume=port.volume[cell];
        ContactPair inventory;
        for(int j=start;j<end;++j){
            const int member=port.groupRows[j];
            for(int p=s.wallEnergy.interfaceRowOffsets[member];p<s.wallEnergy.interfaceRowOffsets[member+1];++p){
                const int f=s.wallEnergy.enabledFaceIds[s.wallEnergy.interfaceSourceIndices[p]];
                inventory.add(s.wallEnergy.gasWallEnergy[f]);
                inventory.add(ugkp::gpu::contactLedgerValue(s.particleWallDepositedEnergy,s.nFaces,f));
                inventory.add(ugkp::gpu::contactLedgerValue(s.particleWallReflectedEnergy,s.nFaces,f));
            }
        }
        const int exampleFace=work.heads[row];
        GpuReal ownerOffset=0,defectJ=0,limit=0;
        const auto inversion=contactOwnerOffset(port,base,volume,inventory,ownerOffset,defectJ,limit);
        const bool valid=anchor>0 && volume>0 && inversion!=ContactInversion::inadmissible;
        if(inversion==ContactInversion::finiteLimit)contactDiagnostic(s,exampleFace,false,defectJ,limit,5);
        if(!valid)contactDiagnostic(s,exampleFace,true,anchor,inventory.high,1);
        const auto value=base.shifted(ownerOffset);
        work.explicitWall[2*row]=value.high;
        work.explicitWall[2*row+1]=value.low;
        state=valid?1:0;
        UGKP_CONTACT_STAT(atomicAdd(&contactSweepStats[16],1ULL);)
        UGKP_CONTACT_STAT(if(valid)atomicAdd(&contactSweepStats[25],1ULL);)
    }
    work.explicitRowState[row]=state;
}

template<bool Prescribed,bool Lens>
__device__ __forceinline__ void publishExplicitContactParcel(DeviceState& s,int i,int lane,unsigned mask,GpuTime dt)
{
    const auto& work=s.particleSolidContact;
    const auto& link=work.links[i];
    const int face=link.face;
    GpuReal wall,low=0;
    if constexpr(Prescribed){
        wall=GpuReal(ugkwp::particleWallTemperature(s,face));
        if(!(wall>0) || !std::isfinite(wall)){
            if(!lane)contactDiagnostic(s,face,true,wall,0,1);
            return;
        }
    }else{
        const int row=work.rowForFace[face];
        if(!work.explicitRowState[row])return;
        wall=work.explicitWall[2*row];
        low=work.explicitWall[2*row+1];
    }
    constexpr auto kind=Lens?ContactParcelKind::lens:ContactParcelKind::cold;
    const GpuReal q=contactParcelWallHeat<kind>(s,i,lane,mask,dt,wall,low);
    if(!lane&&!std::isfinite(q))contactDiagnostic(s,face,true,q,wall,7);
}

template<bool Prescribed>
__global__ void publishExplicitContactParcelsKernel(DeviceState* device,GpuTime requestedDt){
    DeviceState& s=*device;
    const auto& work=s.particleSolidContact;
    const GpuTime dt=ugkwp::particleResidentStepDt(s,requestedDt);
    const int stride=gridDim.x*blockDim.x;
    const int lenses=work.stagedCount,cold=work.coldCount;
    const int width=blockDim.x;
    const int lensBlocks=lenses/width+(lenses%width!=0);
    int block=blockIdx.x;
    for(;block<lensBlocks;block+=gridDim.x){
        const int k=block*width+threadIdx.x;
        if(k<lenses)publishExplicitContactParcel<Prescribed,true>(s,work.parcelIndex[k],0,0,dt);
    }
    const int lane=threadIdx.x&7;
    const unsigned mask=0xffu<<((threadIdx.x&31)/8*8);
    for(int k=(block-lensBlocks)*(width/8)+threadIdx.x/8;k<cold;k+=stride/8)
        publishExplicitContactParcel<Prescribed,false>(s,work.parcelIndex[work.parcelIndexCapacity-1-k],lane,mask,dt);
}

template<bool Prescribed>
__global__ void foldExplicitContactLedgerKernel(DeviceState* device,int stage){
    DeviceState& s=*device;
    auto& work=s.particleSolidContact;
    const auto& port=work.port;
    const int group=blockIdx.x*blockDim.x+threadIdx.x;
    if(!group && stage+1==work.explicitStages)
        work.stagedCount=work.directLensCount=work.coldCount=0;
    if constexpr(Prescribed){
        if(group<work.rows&&work.heads[group]>=0){
            foldParticleContactFace(s,work.heads[group]);
            work.heads[group]=-1;
        }
        return;
    }
    if(group>=port.groups)return;
    const int start=port.groupOffsets[group];
    if(start+stage>=port.groupOffsets[group+1])return;
    const int row=port.groupRows[start+stage];
    work.heads[row]=-1;
    if(!work.explicitRowState[row])return;
    for(int q=s.wallEnergy.interfaceRowOffsets[row];q<s.wallEnergy.interfaceRowOffsets[row+1];++q){
        const int f=s.wallEnergy.enabledFaceIds[s.wallEnergy.interfaceSourceIndices[q]];
        foldParticleContactFace(s,f);
    }
}
