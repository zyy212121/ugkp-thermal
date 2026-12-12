struct CoupledSurfaceRecord {
    PhysicalVec3 solidImpulse{};
    Real shearMass=0;
    PhysicalReal bareFraction=1;
    bool ablating=false;
    CoupledSurfaceSample sample{};
    GasWallResult rates{};
    WallFaceSample acceptedWall{};
    GasQ raw{};
    ExchangePacket primary{},pore{};
    GasWallMatchingSample matching{};
    EnergyReal radiationEnergy=0;
    ugkp::gpu::CompensatedValue<GpuReal> particleHeatAtBegin{};
    unsigned radiationReceiver=0;
    int failed=0,wallTransportCode=0;
    ugkwp::gaswall::WallStatus wallStatus{};
};
__device__ inline void packCoupledSurfaceRecord(int slot,const CoupledSurfaceRecord* records,int count,
    const int* faces,ugkp::thermal::ParticleWallExchangeView particle,
    CoupledSurfaceDownload* output,CoupledWallDownload* wallOutput,
    CoupledRecordFailure* failure,int solids,bool captureDrive){
    if(slot>=count)return;
    const auto& in=records[slot];auto& out=output[slot];
    if(captureDrive){
        out.bulk=in.sample.primitive;out.gradient=in.sample.gradient;out.traction=in.rates.traction;
        out.acceptedWall=in.acceptedWall;
    }
    out.solidImpulse=in.solidImpulse;out.shearMass=in.shearMass;
    out.primary=in.primary;out.pore=in.pore;
    out.radiationEnergy=in.radiationEnergy;out.radiationReceiver=in.radiationReceiver;
    const int face=faces[slot];
    out.impactMass=particle.impactMass&&in.ablating?particle.impactMass[face]:0;
    out.strippedMass=particle.stripping?particle.stripping[face].releasedKg:0;
    out.failed=in.failed||!finite(out.impactMass)||out.impactMass<0||!finite(out.strippedMass)||out.strippedMass<0
        ?(in.failed?in.failed:1):0;
    out.particleWallEnergy=particle.contactHeat(faces[slot]).minus(in.particleHeatAtBegin).high;
    if(wallOutput){
        auto& wall=wallOutput[slot];
        if(captureDrive)wall.matching=in.matching;
        if(captureDrive||in.failed==2){wall.transportCode=in.wallTransportCode;wall.status=in.wallStatus;}
    }
    if(out.failed)atomicMin(&failure->wall,slot);
    if(coupledRecordOwnerFailure(out,solids))atomicMin(&failure->owner,slot);
}
struct CoupledSurfaceArchiveView {
    CoupledSurfaceDownload* surface;
    CoupledWallDownload* wall;
    const std::size_t* frame;
    bool captureDrive=true;
    __device__ CoupledSurfaceArchiveView current(int count) const {
        if(!frame)return *this;
        const auto offset=*frame*std::size_t(count);
        return {surface+offset,wall?wall+offset:nullptr,nullptr,captureDrive};
    }
};

template<bool oneBlock>
__global__ void packCoupledSurfaceKernel(const CoupledSurfaceRecord* records,int count,
    const int* faces,ugkp::thermal::ParticleWallExchangeView particle,CoupledSurfaceArchiveView storage,
    CoupledRecordFailure* failure,int solids,ugkp::diagnostics::DeviceContext* diagnostics)
{
    __shared__ CoupledRecordFailure local;
    if constexpr(oneBlock){
        if(!threadIdx.x)local={count,count};
        __syncthreads();
        failure=&local;
    }
    const auto frame=storage.current(count);
    const int slot=blockIdx.x*blockDim.x+threadIdx.x;
    packCoupledSurfaceRecord(slot,records,count,faces,particle,frame.surface,frame.wall,failure,solids,frame.captureDrive);
    if constexpr(oneBlock){
        __syncthreads();
        if(!threadIdx.x)reportCoupledRecordFailure(local,count,frame.surface,frame.wall,faces,solids,diagnostics);
    }
}
__global__ void validateCoupledSurfaceKernel(const CoupledRecordFailure* failure,int count,
    CoupledSurfaceArchiveView storage,const int* faces,int solids,ugkp::diagnostics::DeviceContext* diagnostics)
{
    if(!blockIdx.x&&!threadIdx.x){
        const auto frame=storage.current(count);
        reportCoupledRecordFailure(*failure,count,frame.surface,frame.wall,faces,solids,diagnostics);
    }
}
inline void enqueueCoupledSurfaceArchive(const CoupledSurfaceRecord* records,int count,const int* faces,
    ugkp::thermal::ParticleWallExchangeView particle,CoupledSurfaceArchiveView storage,
    CoupledRecordFailure* failure,int solids,ugkp::diagnostics::DeviceContext* diagnostics,
    int threads,cudaStream_t stream)
{
    if(!count)return;
    if(count<=threads){
        packCoupledSurfaceKernel<true><<<1,threads,0,stream>>>(records,count,faces,particle,storage,
            failure,solids,diagnostics);
    }else{
        resetCoupledRecordFailure<<<1,1,0,stream>>>(failure,count);
        packCoupledSurfaceKernel<false><<<(count+threads-1)/threads,threads,0,stream>>>(records,count,faces,
            particle,storage,failure,solids,diagnostics);
        validateCoupledSurfaceKernel<<<1,1,0,stream>>>(failure,count,storage,faces,solids,diagnostics);
    }
}
