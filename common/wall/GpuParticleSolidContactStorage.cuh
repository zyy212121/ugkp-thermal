#pragma once

__global__ void mapParticleContactRows(int n,const int* offsets,const int* sources,
    const int* faceIds,const int* enabled,int* rowForFace){
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row<n)for(int j=offsets[row];j<offsets[row+1];++j)
        rowForFace[faceIds[sources[j]]]=enabled[row]?row:-1;
}

int prepareParticleContactRows(DeviceState* s,int rows,
    const ugkp::gpu::ParticleSolidContactPort* port,const int* faceRows){
    auto& work=s->particleSolidContact;
    const int previousRows=work.rows;
    const int previousGroups=work.port.groups;
    const int previousDirectory=work.directoryLevel;
    const bool previousFlat=work.explicitFlat;
    const int previousStages=work.explicitStages;
    auto reserve=[&](auto*& field,int& capacity,int required,const char* what){
        if(field && capacity>=required)return 0;
        using Value=typename std::remove_pointer<typename std::remove_reference<decltype(field)>::type>::type;
        Value* replacement=nullptr;
        if(allocate(replacement,required,what))return 1;
        release(field);field=replacement;capacity=required;
        return 0;
    };
    const bool stage=s->coldWallSolidificationEnabled;
    if(reserve(work.rowForFace,work.faceCapacity,s->nFaces,"allocate particle contact face map")
        ||(stage && (reserve(work.heads,work.rowCapacity,rows,"allocate particle contact row heads")
        ||reserve(work.links,work.parcelCapacity,s->particleCapacity,"allocate particle contact links"))))return 1;
    work.directoryLevel=stage && ugkp::gpu::workPlan().boundaryFaceLevel!=0;
    work.rows=stage ? rows : 0;
    work.explicitFlat=stage && ugkp::gpu::workPlan().boundaryFaceLevel==2;
    if(work.directoryLevel==1){
        if(reserve(work.parcelIndex,work.parcelIndexCapacity,s->particleCapacity,"allocate particle contact directory"))
            return 1;
        if(!work.explicitFlat && (reserve(work.rowCount,work.rowCountCapacity,rows,"allocate particle contact row counts")
            ||reserve(work.rowOffset,work.rowOffsetCapacity,rows+1,"allocate particle contact row offsets")
            ||reserve(work.staged,work.stagedCapacity,s->particleCapacity,"allocate particle contact staging")))
            return 1;
    }
    work.explicitStages=work.explicitFlat?1:0;
    if(work.explicitFlat && port){
        std::vector<int> offsets(port->groups+1);
        const auto copied=cudaMemcpy(offsets.data(),port->groupOffsets,
            offsets.size()*sizeof(int),cudaMemcpyDeviceToHost);
        if(copied!=cudaSuccess){setLastError("read particle contact group layout",copied);return 1;}
        int stages=0;
        for(int g=0;g<port->groups;++g)stages=std::max(stages,offsets[g+1]-offsets[g]);
        if(reserve(work.explicitWall,work.explicitWallCapacity,2*rows,"allocate particle contact explicit walls")
            ||reserve(work.explicitRowState,work.explicitRowStateCapacity,rows,"allocate particle contact explicit states"))
            return 1;
        work.explicitStages=stages;
    }
    work.port=port?*port:ugkp::gpu::ParticleSolidContactPort{};
    auto error=faceRows
        ? cudaMemcpy(work.rowForFace,faceRows,s->nFaces*sizeof(int),cudaMemcpyHostToDevice)
        : cudaMemset(work.rowForFace,-1,s->nFaces*sizeof(int));
    if(error==cudaSuccess&&work.explicitFlat&&port)error=cudaMemset(work.explicitRowState,0,rows*sizeof(int));
    if(error==cudaSuccess && stage)error=cudaMemset(work.heads,-1,rows*sizeof(int));
    if(work.directoryLevel==1){
        if(error==cudaSuccess && !work.explicitFlat)error=cudaMemset(work.rowCount,0,rows*sizeof(int));
        if(error==cudaSuccess && !work.explicitFlat)error=cudaMemset(work.rowOffset,0,(rows+1)*sizeof(int));
        work.stagedCount=work.directLensCount=work.coldCount=0;
    }
    if(error==cudaSuccess)error=cudaMemcpy(
        reinterpret_cast<unsigned char*>(s->deviceState)+offsetof(DeviceState,particleSolidContact),
        &work,sizeof(work),cudaMemcpyHostToDevice);
    if(error!=cudaSuccess){setLastError("initialize particle and solid contact workspace",error);return 1;}
    if(previousRows!=work.rows || previousGroups!=work.port.groups
        || previousDirectory!=work.directoryLevel || previousFlat!=work.explicitFlat
        || previousStages!=work.explicitStages)
        ++s->particleGraphEpoch;
    return 0;
}

int bindPrescribedParticleContact(DeviceState* s,const unsigned char* contactFaces){
    if(!contactFaces||!s->coldWallSolidificationEnabled||!s->particleWallHeatTransferEnabled)return 0;
    std::vector<int> map(s->nFaces,-1);
    int rows=0;
    for(int f=0;f<s->nFaces;++f)if(contactFaces[f])map[f]=rows++;
    return rows?prepareParticleContactRows(s,rows,nullptr,map.data()):0;
}

int bindParticleSolidContact(DeviceState* s,const ugkp::gpu::ThermalInterfaceStateDeviceView& view){
    if(!s->particleWallHeatTransferEnabled||!view.particleContact.groups)return 0;
    const auto& port=view.particleContact;
    if(s->coldWallSolidificationEnabled && s->coldWallSolidificationParameters.wallTransientResistance
       && !(port.interfaceProperties && port.boundaryFaces && port.valueDelta)){
        setLastErrorText("missing solid cell distance or interface properties for wall conduction");
        return 1;
    }
    if(prepareParticleContactRows(s,view.faces,&port,nullptr))return 1;
    auto& wall=s->wallEnergy;
    auto& work=s->particleSolidContact;
    mapParticleContactRows<<<(view.faces+s->fixedFaceBlockThreads-1)/s->fixedFaceBlockThreads,s->fixedFaceBlockThreads>>>(
        view.faces,wall.interfaceRowOffsets,wall.interfaceSourceIndices,wall.enabledFaceIds,view.contactEnabled,work.rowForFace);
    auto error=cudaGetLastError();
    if(error!=cudaSuccess){setLastError("map particle and solid contact rows",error);return 1;}
    return 0;
}

constexpr int contactDirectoryBlockThreads=1024;
__global__ void __launch_bounds__(contactDirectoryBlockThreads)
buildContactParcelDirectoryKernel(DeviceState* device){
    DeviceState& s=*device;
    auto& work=s.particleSolidContact;
    const int n=work.rows;
    const int lane=threadIdx.x&31,warp=threadIdx.x>>5,warps=blockDim.x>>5;
    __shared__ int warpTotal[32];
    __shared__ int carry;
    if(!threadIdx.x)carry=0;
    __syncthreads();
    for(int first=0;first<n;first+=blockDim.x){
        const int r=first+threadIdx.x;
        const int count=r<n?work.rowCount[r]:0;
        int inclusive=count;
        for(int d=1;d<32;d<<=1){
            const int up=__shfl_up_sync(0xffffffffu,inclusive,d);
            if(lane>=d)inclusive+=up;
        }
        if(lane==31)warpTotal[warp]=inclusive;
        __syncthreads();
        if(!warp){
            int total=lane<warps?warpTotal[lane]:0;
            for(int d=1;d<32;d<<=1){
                const int up=__shfl_up_sync(0xffffffffu,total,d);
                if(lane>=d)total+=up;
            }
            if(lane<warps)warpTotal[lane]=total;
        }
        __syncthreads();
        const int exclusive=carry+(warp?warpTotal[warp-1]:0)+inclusive-count;
        if(r<n){work.rowOffset[r]=exclusive;work.rowCount[r]=0;}
        __syncthreads();
        if(threadIdx.x==blockDim.x-1)carry=exclusive+count;
        __syncthreads();
    }
    if(!threadIdx.x)work.rowOffset[n]=carry;
    __syncthreads();
    const int total=work.stagedCount;
    for(int k=threadIdx.x;k<total;k+=blockDim.x){
        const auto stage=work.staged[k];
        const int row=work.rowForFace[work.links[stage.parcel].face];
        work.parcelIndex[work.rowOffset[row]+stage.rank]=stage.parcel;
    }
    __syncthreads();
    if(!threadIdx.x)work.stagedCount=work.directLensCount=0;
#ifdef UGKP_DEVELOPMENT_PROBES
    if(!threadIdx.x)++contactSweepStats[26];
#endif
}

template<bool Prescribed>
inline void launchParticleContactRows(DeviceState* s,GpuTime dt,int contactThreads,int coldThreads,cudaStream_t stream){
    const auto& work=s->particleSolidContact;
    const int groups=Prescribed?work.rows:work.port.groups;
    if(work.explicitFlat){
        const int width=independentParticleThreads(s,groups,128);
        const int groupGrid=(groups+width-1)/width;
        for(int stage=0;stage<work.explicitStages;++stage){
            if constexpr(!Prescribed)
                prepareExplicitContactWallKernel<<<groupGrid,width,0,stream>>>(s->deviceState,stage);
            publishExplicitContactParcelsKernel<Prescribed><<<s->coldWallWorkGrid,coldThreads,0,stream>>>(s->deviceState,dt);
            foldExplicitContactLedgerKernel<Prescribed><<<groupGrid,width,0,stream>>>(s->deviceState,stage);
        }
    }else{
        const auto scratch=(contactThreads/8)*(sizeof(int)+2*sizeof(GpuReal));
        exchangeParticleHeatWithSolidKernel<Prescribed><<<groups,contactThreads,scratch,stream>>>(s->deviceState,dt);
    }
}
