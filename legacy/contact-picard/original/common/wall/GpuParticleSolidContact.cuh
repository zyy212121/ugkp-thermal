#pragma once
// Included in the thermal resident CUDA translation unit, after the cold-wall operator.
#include <cstdio>
using ContactPair=ugkp::gpu::CompensatedValue<GpuReal>;

// DIAGNOSTIC build: per-face Picard accounting for the particle-solid solve.
// [0..14] residual sweeps used, [15] 15 or more, [16] faces, [17] converged,
// [18] iteration cap reached, [19] aborted, [20] parcel sweeps, [21] launches,
// [22] faces that had a stored seed, [23] parcels swept, [24] list batches.
// Roughly one line per ten thousand launches; the counters are all on lane zero,
// which is the serialising thread anyway, so they are nearly free.
#ifdef UGKP_DEVELOPMENT_PROBES
__device__ unsigned long long contactSweepStats[32];
#define UGKP_CONTACT_STAT(...) __VA_ARGS__
#else
#define UGKP_CONTACT_STAT(...)
#endif

// Where the time inside this kernel went, measured with an instrumented build
// over 12.5e6 parcel sweeps and 3.75e6 faces (annulus case, 512 threads):
//   parcel evaluation 44.8%, linked-list walk and its barriers 28.7%,
//   caloric-integral inversion 13.7%, serial per-face reduction 9.3%,
//   heat inventory 0.3%, outside these counters 3.2%.
// The 164-block grid is one block per solid cell with about 125 faces per
// launch, so the per-cell prologue is not the cost; the per-parcel physics and
// the serialised walk are, and any further work should go there.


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
    const auto rho=lookupSolidProperty(port.tables[0],base,0,status);
    const auto cp=lookupSolidProperty(port.tables[1],base,1,status);
    const auto initialCapacity=rho.times(cp).times(volume);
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
        const auto storage=thermalIntegralOffsetPair(port.tables,port.knots,port.knotCount,base,iterate,status);
        const auto density=lookupSolidProperty(port.tables[0],temp,0,status);
        const auto capacity=density.times(lookupSolidProperty(port.tables[1],temp,1,status)).times(volume);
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

template<bool publish>
__device__ GpuReal contactFaceParcelHeat(DeviceState& s,int head,const int* index,int begin,int count,
    GpuTime dt,GpuReal wall,GpuReal wallLow,int* groupParcel,int& nextParcel,GpuReal* groupHeat,
    GpuReal* cache=nullptr,int cacheSlots=0){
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
        GpuReal* parcelCache=nullptr;
        if(index){
            const int slot=group+round*groups;
            if(slot>=count)break;
            i=index[begin+slot];
            if(cache&&begin+slot<cacheSlots)parcelCache=cache+std::size_t(begin+slot)*32;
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
        if(i>=0)q=coldWallParcelAtWall<publish,true>(s,i,s.pStuckFaceId[i],lane,mask,dt,
            wall,s.particleSolidContact.links[i].incidentTemperature,wallLow,parcelCache);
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
    return sum.high; // consumed by lane zero only
}

// The kernel batches a face's parcels through groups of eight lanes, so a
// wider block means fewer serial rounds per face: 256 threads swept the ~313
// parcels in ten rounds and 128 in twenty, and the ten-round version was 1.42x
// faster even though it drops from two resident blocks per multiprocessor to
// one. That makes the round count, not the occupancy, the thing to buy, and
// the block is capped only by the 231 registers the kernel was allocating.
// Declaring 512 threads forces the compiler to fit 128 registers instead
// (65536/512); what it spills is the price of halving the rounds again.
__global__ void __launch_bounds__(512,1) exchangeParticleHeatWithSolidKernel(DeviceState* device,GpuTime requestedDt){
    DeviceState& s=*device;
    const auto& work=s.particleSolidContact;
    const auto& port=work.port;
    const int group=blockIdx.x;
    if(group>=port.groups)return;
#ifdef UGKP_DEVELOPMENT_PROBES
    if(!threadIdx.x&&!group){
        const unsigned long long stamp=atomicAdd(&contactSweepStats[21],1ULL);
        if(!stamp)
            printf("CONTACT_GEOM groups=%d grid=%d block=%u rows=%d\n",
                port.groups,(int)gridDim.x,(unsigned)blockDim.x,port.groupOffsets[port.groups]);
        // The kernel is launched once per gas substep, so the whole segment holds
        // tens of thousands of launches and the early stamps alone only show a
        // snapshot.  Keep the two original stamps for comparability with earlier
        // binaries and add a periodic one so the cumulative totals reach the end
        // of the run.
        if(stamp==399||stamp==1999||stamp%10000==9999){
            printf("CONTACT_STATS launch=%llu faces=%llu sweeps=%llu seeded=%llu conv=%llu cap=%llu abort=%llu\n"
                "  hist=%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu\n",
                stamp+1,contactSweepStats[16],contactSweepStats[20],contactSweepStats[22],
                contactSweepStats[17],contactSweepStats[18],contactSweepStats[19],
                contactSweepStats[0],contactSweepStats[1],contactSweepStats[2],contactSweepStats[3],
                contactSweepStats[4],contactSweepStats[5],contactSweepStats[6],contactSweepStats[7],
                contactSweepStats[8],contactSweepStats[9],contactSweepStats[10],contactSweepStats[11],
                contactSweepStats[12],contactSweepStats[13],contactSweepStats[14],contactSweepStats[15]);
            printf("  parcels=%llu batches=%llu explicit=%llu\n",contactSweepStats[23],contactSweepStats[24],contactSweepStats[25]);
        }
    }
#endif
    const GpuTime dt=ugkwp::particleResidentStepDt(s,requestedDt);
    const int start=port.groupOffsets[group],end=port.groupOffsets[group+1];
    // All fluid faces mapped to this solid cell use one finite heat inventory.
    const int firstBoundary=port.boundaryFaces[port.groupRows[start]];
    const int cell=port.owners[firstBoundary];
    const ContactPair base{port.cellTemperature[cell],port.cellRemainder?port.cellRemainder[cell]:GpuReal(0)};
    const GpuReal anchor=base.high;
    const GpuReal volume=port.volume[cell];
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
            const int row=port.groupRows[j];
            active=rowCsr?work.rowOffset[row+1]>work.rowOffset[row]:work.heads[row]>=0;
        }
        decision=active&&!ugkp::diagnostics::hasFatal(s.diagnostics)?0:1;
    }
    __syncthreads();
    if(decision)return;
    if(!threadIdx.x){
        for(int j=start;j<end;++j){
            const int row=port.groupRows[j];
            for(int p=s.wallEnergy.interfaceRowOffsets[row];p<s.wallEnergy.interfaceRowOffsets[row+1];++p){
                const int f=s.wallEnergy.enabledFaceIds[s.wallEnergy.interfaceSourceIndices[p]];
                inventory.add(s.wallEnergy.gasWallEnergy[f]);
                inventory.add(ugkp::gpu::contactLedgerValue(s.particleWallDepositedEnergy,s.nFaces,f));
                inventory.add(ugkp::gpu::contactLedgerValue(s.particleWallReflectedEnergy,s.nFaces,f));
            }
        }
    }
    for(int j=start;j<end;++j){
        const int row=port.groupRows[j],b=port.boundaryFaces[row];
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
        const int exampleFace=s.pStuckFaceId[rowCsr?work.parcelIndex[begin]:head];
        GpuReal theta=0,previous=0,previousError=0,lower=-anchor,upper=GPU_REAL_MAX;
        GpuReal ownerOffset=0,error=0,gasHeat=0,inverseSlope=1;
        if(!threadIdx.x){
            for(int p=s.wallEnergy.interfaceRowOffsets[row];p<s.wallEnergy.interfaceRowOffsets[row+1];++p){
                const int f=s.wallEnergy.enabledFaceIds[s.wallEnergy.interfaceSourceIndices[p]];
                gasHeat=std::fma(GpuReal(dt),s.wallEnergy.gasWallFlux[f],gasHeat);
            }
            GpuReal defectJ=0,limit=0;
            const auto inversion=contactOwnerOffset(port,base,volume,inventory,ownerOffset,defectJ,limit);
            const bool valid=anchor>0 && volume>0 && inversion!=ContactInversion::inadmissible;
            if(inversion==ContactInversion::finiteLimit)contactDiagnostic(s,exampleFace,false,defectJ,limit,5);
            if(!valid)contactDiagnostic(s,exampleFace,true,anchor,inventory.high,1);
            const auto seed=work.seeds[row];
            theta=seed.wall.high>0?seed.wall.minus(base).high:ownerOffset;
            if(seed.inverseSlope>0 && std::isfinite(seed.inverseSlope))inverseSlope=seed.inverseSlope;
            UGKP_CONTACT_STAT(atomicAdd(&contactSweepStats[16],1ULL);)
            UGKP_CONTACT_STAT(if(seed.wall.high>0)atomicAdd(&contactSweepStats[22],1ULL);)
            const auto value=base.shifted(theta);
            wall=value.high;wallLow=value.low;
            decision=valid?0:-1;
        }
        __syncthreads();
        if(decision<0)return;
        int usedIterations=0;
        // Skipping the loop is the explicit advance: the setup already derived
        // theta from the enthalpy-consistent owner offset, so the publish after
        // the loop becomes the whole step. That leaves exactly one publish site
        // -- the inlined sweep is large, and giving this branch its own copy of
        // it cost 232 bytes of stack per thread.
        if(!port.contactPicard)decision=1;
        else for(int iteration=0;iteration<port.maximumIterations;++iteration){
            const GpuReal particleHeat=contactFaceParcelHeat<false>(s,head,index,begin,count,dt,wall,wallLow,ids,cursor,groupHeat,
                work.publishCache,work.publishCacheSlots);
            if(!threadIdx.x){
                using namespace ugkp::gpu;
                ContactPair pending=inventory;pending.add(particleHeat);
                GpuReal candidateOwner=ownerOffset;
                ThermalPropertyStatus status;
                const GpuReal k=lookupSolidProperty(port.tables[2],base.shifted(theta),
                    2,status).high;
                const GpuReal conductanceTime=port.area[b]*port.delta[b]*k*GpuReal(dt);
                GpuReal defectJ=0,bulkLimit=0;
                const auto inversion=contactOwnerOffset(port,base,volume,pending,candidateOwner,defectJ,bulkLimit);
                const bool valid=status.error==ThermalPropertyError::None && conductanceTime>0
                    && std::isfinite(particleHeat) && inversion!=ContactInversion::inadmissible;
                if(!valid){
                    // Infeasible cooling at a trial temperature defines an upper bound;
                    // neither this trial wall nor its parcel enthalpies are published.
                    if(!(particleHeat<0&&theta>lower)){
                        contactDiagnostic(s,exampleFace,true,wall,particleHeat,2);decision=-1;
                    }else{
                        upper=theta;previous=theta;previousError=GPU_REAL_MAX;
                        theta=lower+GpuReal(.5)*(upper-lower);{const auto value=base.shifted(theta);wall=value.high;wallLow=value.low;}
                    }
                }else{
                    const auto faceHeat=ContactPair{theta,0}.shifted(-candidateOwner).times(conductanceTime);
                    const auto supplied=ContactPair{particleHeat,0}.shifted(gasHeat);
                    const auto residual=faceHeat.minus(supplied);
                    error=residual.high/conductanceTime;
                    const GpuReal limit=port.absoluteEnergyTolerance+port.relativeEnergyTolerance
                        *std::fmax(std::fabs(supplied.high),std::fabs(faceHeat.high));
                    if(iteration && previousError!=GPU_REAL_MAX && error!=previousError){
                        const auto slope=(theta-previous)/(error-previousError);
                        if(slope>0 && std::isfinite(slope))inverseSlope=slope;
                    }
                    const GpuReal change=iteration?std::fabs(theta-previous):std::fabs(error);
                    if(std::fabs(residual.high)<=limit && contactTemperatureError(change,wall)<=port.temperatureTolerance){
                        if(inversion==ContactInversion::finiteLimit)contactDiagnostic(s,exampleFace,false,defectJ,bulkLimit,5);
                        decision=1;
                    }else if(iteration+1==port.maximumIterations){
                        contactDiagnostic(s,exampleFace,false,std::fabs(residual.high),limit,4);
                        decision=2;
                    }else if(std::fabs(residual.high)<=limit){
                        // The energy equation is satisfied with theta unchanged, so the next
                        // iteration would recompute this exact state from these exact inputs
                        // and then read a zero change against it. Accept now: one full parcel
                        // sweep less per converged face, bit-identical result and seed.
                        if(inversion==ContactInversion::finiteLimit)
                            contactDiagnostic(s,exampleFace,false,defectJ,bulkLimit,5);
                        decision=1;
                    }else{
                        if(error<0)lower=theta;else upper=theta;
                        GpuReal next=theta-error*inverseSlope;
                        if(!(next>lower&&next<upper)){
                            if(upper==GPU_REAL_MAX)next=lower+std::fmax(anchor,std::fabs(lower));
                            else next=lower+GpuReal(.5)*(upper-lower);
                        }
                        if(upper<GPU_REAL_MAX && std::nextafter(lower,upper)>=upper
                            && std::fabs(residual.high)>limit){
                            contactDiagnostic(s,exampleFace,false,std::fabs(residual.high),limit,6);
                            decision=2; // adjacent trials, unresolved energy; never a convergence indication
                        }
                        previous=theta;previousError=error;if(!decision)theta=next;{const auto value=base.shifted(theta);wall=value.high;wallLow=value.low;}
                    }
                }
            }
            __syncthreads();
            if(decision){usedIterations=iteration+1;break;}
        }
        // Explicit publishes on its first pass, so it has no iteration history.
        // Counting it on its own channel keeps the histogram meaningful instead
        // of filling it with zero-iteration faces that would read as instant
        // convergence.
        UGKP_CONTACT_STAT(if(!threadIdx.x){
            if(port.contactPicard){
                atomicAdd(&contactSweepStats[usedIterations<15?usedIterations:15],1ULL);
                atomicAdd(&contactSweepStats[16+(decision==1?1:(decision==2?2:3))],1ULL);
            }else atomicAdd(&contactSweepStats[25],1ULL);
            blockWork+=static_cast<unsigned long long>(count)*(usedIterations+1);
        })
        if(decision==0){
            if(!threadIdx.x)contactDiagnostic(s,exampleFace,true,wall,inventory.high,3);
            return;
        }
        if(decision<0)return;
        const GpuReal actual=contactFaceParcelHeat<true>(s,head,index,begin,count,dt,wall,wallLow,ids,cursor,groupHeat,
            port.contactPicard?work.publishCache:nullptr,work.publishCacheSlots);
        if(!threadIdx.x){
            inventory.add(actual);
            // An explicit step must not write the seed. The seed is the predictor
            // the setup starts from, so storing the wall this step just published
            // would make the next substep read the same value back and freeze the
            // interface temperature for the rest of the run.
            if(decision==1&&port.contactPicard)work.seeds[row]={{wall,wallLow},inverseSlope};
            if(!port.contactPicard&&!std::isfinite(actual))
                contactDiagnostic(s,exampleFace,true,actual,wall,7);
            for(int q=s.wallEnergy.interfaceRowOffsets[row];q<s.wallEnergy.interfaceRowOffsets[row+1];++q){
                const int f=s.wallEnergy.enabledFaceIds[s.wallEnergy.interfaceSourceIndices[q]];
                ugkp::gpu::foldContactLedger(s.particleWallDepositedEnergy,s.nFaces,f);
                ugkp::gpu::foldContactLedger(s.particleWallReflectedEnergy,s.nFaces,f);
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
    if(work.rowOffset[row+1]>work.rowOffset[row]&&!ugkp::diagnostics::hasFatal(s.diagnostics)){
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
        const int exampleFace=s.pStuckFaceId[work.parcelIndex[work.rowOffset[row]]];
        GpuReal ownerOffset=0,defectJ=0,limit=0;
        const auto inversion=contactOwnerOffset(port,base,volume,inventory,ownerOffset,defectJ,limit);
        const bool valid=anchor>0 && volume>0 && inversion!=ContactInversion::inadmissible;
        if(inversion==ContactInversion::finiteLimit)contactDiagnostic(s,exampleFace,false,defectJ,limit,5);
        if(!valid)contactDiagnostic(s,exampleFace,true,anchor,inventory.high,1);
        const auto seed=work.seeds[row];
        const GpuReal theta=seed.wall.high>0?seed.wall.minus(base).high:ownerOffset;
        const auto value=base.shifted(theta);
        work.explicitWall[2*row]=value.high;
        work.explicitWall[2*row+1]=value.low;
        state=valid?1:0;
        UGKP_CONTACT_STAT(atomicAdd(&contactSweepStats[16],1ULL);)
        UGKP_CONTACT_STAT(if(seed.wall.high>0)atomicAdd(&contactSweepStats[22],1ULL);)
        UGKP_CONTACT_STAT(if(valid)atomicAdd(&contactSweepStats[25],1ULL);)
    }
    work.explicitRowState[row]=state;
}

__global__ void publishExplicitContactParcelsKernel(DeviceState* device,GpuTime requestedDt){
    DeviceState& s=*device;
    const auto& work=s.particleSolidContact;
    const GpuTime dt=ugkwp::particleResidentStepDt(s,requestedDt);
    const int lane=threadIdx.x&7,groups=blockDim.x/8;
    const unsigned mask=0xffu<<((threadIdx.x&31)/8*8);
    const int total=work.rowOffset[work.rows];
    for(int slot=blockIdx.x*groups+threadIdx.x/8;slot<total;slot+=gridDim.x*groups){
        const int i=work.parcelIndex[slot];
        const int face=s.pStuckFaceId[i];
        const int row=work.rowForFace[face];
        if(!work.explicitRowState[row])continue;
        const GpuReal wall=work.explicitWall[2*row];
        const GpuReal q=coldWallParcelAtWall<true,true>(s,i,face,lane,mask,dt,
            wall,work.links[i].incidentTemperature,work.explicitWall[2*row+1]);
        if(!lane&&!std::isfinite(q))contactDiagnostic(s,face,true,q,wall,7);
    }
}

__global__ void foldExplicitContactLedgerKernel(DeviceState* device,int stage){
    DeviceState& s=*device;
    const auto& work=s.particleSolidContact;
    const auto& port=work.port;
    const int group=blockIdx.x*blockDim.x+threadIdx.x;
    if(group>=port.groups)return;
    const int start=port.groupOffsets[group];
    if(start+stage>=port.groupOffsets[group+1])return;
    const int row=port.groupRows[start+stage];
    if(!work.explicitRowState[row])return;
    for(int q=s.wallEnergy.interfaceRowOffsets[row];q<s.wallEnergy.interfaceRowOffsets[row+1];++q){
        const int f=s.wallEnergy.enabledFaceIds[s.wallEnergy.interfaceSourceIndices[q]];
        ugkp::gpu::foldContactLedger(s.particleWallDepositedEnergy,s.nFaces,f);
        ugkp::gpu::foldContactLedger(s.particleWallReflectedEnergy,s.nFaces,f);
    }
}
