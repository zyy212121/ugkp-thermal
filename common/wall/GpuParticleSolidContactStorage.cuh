#pragma once

__global__ void mapParticleContactRows(int n,const int* offsets,const int* sources,
    const int* faceIds,const int* enabled,int* rowForFace){
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row<n)for(int j=offsets[row];j<offsets[row+1];++j)
        rowForFace[faceIds[sources[j]]]=enabled[row]?row:-1;
}

int bindParticleSolidContact(DeviceState* s,const ugkp::gpu::ThermalInterfaceStateDeviceView& view){
    if(!s->coldWallSolidificationEnabled||!s->particleWallHeatTransferEnabled||!view.particleContact.groups)return 0;
    auto& work=s->particleSolidContact;
    auto& wall=s->wallEnergy;
    auto reserve=[&](auto*& field,int& capacity,int required,const char* what){
        if(field && capacity>=required)return 0;
        using Value=typename std::remove_pointer<typename std::remove_reference<decltype(field)>::type>::type;
        Value* replacement=nullptr;
        if(allocate(replacement,required,what))return 1;
        release(field);field=replacement;capacity=required;
        return 0;
    };
    if(reserve(work.rowForFace,work.faceCapacity,s->nFaces,"allocate particle contact face map")
        ||reserve(work.heads,work.rowCapacity,view.faces,"allocate particle contact row heads")
        ||reserve(work.seeds,work.seedCapacity,view.faces,"allocate particle contact initial guesses")
        ||reserve(work.links,work.parcelCapacity,s->particleCapacity,"allocate particle contact links"))return 1;
    work.directoryLevel=ugkp::gpu::workPlan().boundaryFaceLevel==0?0:1;
    work.rows=view.faces;
    if(work.directoryLevel==1
        &&(reserve(work.rowCount,work.rowCountCapacity,view.faces,"allocate particle contact row counts")
        ||reserve(work.rowOffset,work.rowOffsetCapacity,view.faces+1,"allocate particle contact row offsets")
        ||reserve(work.stagedCount,work.stagedCountCapacity,1,"allocate particle contact staging counter")
        ||reserve(work.staged,work.stagedCapacity,s->particleCapacity,"allocate particle contact staging")
        ||reserve(work.parcelIndex,work.parcelIndexCapacity,s->particleCapacity,"allocate particle contact directory")))
        return 1;
    work.publishCacheSlots=0;
    if(work.directoryLevel==1&&view.particleContact.contactPicard){
        const int slots=s->particleCapacity<(1<<19)?s->particleCapacity:(1<<19);
        if(reserve(work.publishCache,work.publishCacheCapacity,slots*32,"allocate particle contact publish cache"))return 1;
        work.publishCacheSlots=slots;
    }
    work.explicitFlat=0;
    work.explicitStages=0;
    if(ugkp::gpu::workPlan().boundaryFaceLevel==2){
        if(view.particleContact.contactPicard){
            setLastErrorText("boundaryFace B2 sweeps the explicit particle contact only: "
                "set thermalCoupling/particleContactPicard 0, or use boundaryFace B1 for the Picard coupling");
            return 1;
        }
        std::vector<int> offsets(view.particleContact.groups+1);
        const auto copied=cudaMemcpy(offsets.data(),view.particleContact.groupOffsets,
            offsets.size()*sizeof(int),cudaMemcpyDeviceToHost);
        if(copied!=cudaSuccess){setLastError("read particle contact group layout",copied);return 1;}
        int stages=0;
        for(int g=0;g<view.particleContact.groups;++g)stages=std::max(stages,offsets[g+1]-offsets[g]);
        if(reserve(work.explicitWall,work.explicitWallCapacity,2*view.faces,"allocate particle contact explicit walls")
            ||reserve(work.explicitRowState,work.explicitRowStateCapacity,view.faces,"allocate particle contact explicit states"))
            return 1;
        work.explicitFlat=1;
        work.explicitStages=stages;
    }
    work.port=view.particleContact;
    auto error=cudaMemset(work.rowForFace,-1,s->nFaces*sizeof(int));
    if(error==cudaSuccess&&work.explicitFlat)error=cudaMemset(work.explicitRowState,0,view.faces*sizeof(int));
    if(error==cudaSuccess)error=cudaMemset(work.heads,-1,view.faces*sizeof(int));
    if(error==cudaSuccess)error=cudaMemset(work.seeds,0,view.faces*sizeof(*work.seeds));
    if(work.directoryLevel==1){
        if(error==cudaSuccess)error=cudaMemset(work.rowCount,0,view.faces*sizeof(int));
        if(error==cudaSuccess)error=cudaMemset(work.rowOffset,0,(view.faces+1)*sizeof(int));
        if(error==cudaSuccess)error=cudaMemset(work.stagedCount,0,sizeof(int));
    }
    if(error==cudaSuccess)error=cudaMemcpy(
        reinterpret_cast<unsigned char*>(s->deviceState)+offsetof(DeviceState,particleSolidContact),
        &work,sizeof(work),cudaMemcpyHostToDevice);
    if(error!=cudaSuccess){setLastError("initialize particle and solid contact workspace",error);return 1;}
    mapParticleContactRows<<<(view.faces+s->fixedFaceBlockThreads-1)/s->fixedFaceBlockThreads,s->fixedFaceBlockThreads>>>(
        view.faces,wall.interfaceRowOffsets,wall.interfaceSourceIndices,wall.enabledFaceIds,view.contactEnabled,work.rowForFace);
    error=cudaGetLastError();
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
    const int total=*work.stagedCount;
    for(int k=threadIdx.x;k<total;k+=blockDim.x){
        const auto stage=work.staged[k];
        const int row=work.rowForFace[s.pStuckFaceId[stage.parcel]];
        work.parcelIndex[work.rowOffset[row]+stage.rank]=stage.parcel;
    }
    __syncthreads();
    if(!threadIdx.x)*work.stagedCount=0;
#ifdef UGKP_DEVELOPMENT_PROBES
    if(!threadIdx.x)++contactSweepStats[26];
#endif
}
