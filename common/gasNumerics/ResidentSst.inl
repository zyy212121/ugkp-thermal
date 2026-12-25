static int syncSstConfiguration(DeviceState* s, const char* name, bool retainConstants)
{
    const size_t first = offsetof(DeviceState, sstConfigured);
    const size_t last = retainConstants ? offsetof(DeviceState, sstJayatillekeP)
        : offsetof(DeviceState, sstThermalYPlus) + sizeof(s->sstThermalYPlus);
    const cudaError_t err = cudaMemcpy
    (
        reinterpret_cast<unsigned char*>(s->deviceState) + first,
        reinterpret_cast<const unsigned char*>(s) + first,
        last - first,
        cudaMemcpyHostToDevice
    );
    if (err != cudaSuccess)
    {
        setLastError(name, err);
        return 1;
    }
    return 0;
}

extern "C" int ugkwpGpuResidentStrictConfigureSst(void* handle,const ugkwp::SstConfiguration* input)
{
    DeviceState* s=asState(handle);
    if (validateState(s,"configure SST")) return 1;
    if (!input || !input->k || !input->omega || !input->wallDistance
        || !input->boundaryKMode || !input->boundaryOmegaMode
        || !input->boundaryK || !input->boundaryOmega || !input->wallOwnerFace
        || (s->nFaces>s->nInternalFaces && !input->boundaryTreatment))
    {
        setLastErrorText("null SST configuration array");
        return 1;
    }
    const auto& c=*input;
    const int wallTreatment=ugkwp::gaswall::canonicalWallTreatment(c.wallTreatment);
    if (wallTreatment<0 || wallTreatment>2)
    {
        setLastErrorText("unavailable SST wall operator");
        return 1;
    }
    if (s->gasSpecies.mode!=ugkwp::GasMode::SingleLegacy)
    {
        const auto capability=ugkwp::validateGasCapabilities
            (sharedGasCapabilityRequest(s,s->gasSpecies.mode,wallTreatment));
        if (!capability) {setLastErrorText(capability.message);return 1;}
    }
    for (int f=s->nInternalFaces;f<s->nFaces;++f)
        if (c.boundaryKMode[f]<0 || c.boundaryKMode[f]>2
            || c.boundaryOmegaMode[f]<0 || c.boundaryOmegaMode[f]>2)
        {
            setLastErrorText("invalid SST boundary mode");
            return 1;
        }
    if (prepareSstOwners(s)) return 1;

    const int previousConfigured=s->sstConfigured;
    const auto previousKappa=s->sstWallKappa,previousE=s->sstWallE;
    const bool retainInventory=previousConfigured && s->gasSpecies.mode!=ugkwp::GasMode::SingleLegacy;
    const auto configurationFailed=[&]()
    {
        s->sstConfigured=previousConfigured;
        s->sstWallKappa=previousKappa;
        s->sstWallE=previousE;
        return 1;
    };
    ugkwp::configureSstModel(s->sstCoefficients,c.model);
    s->sstKMin=GpuReal(c.kMin);
    s->sstOmegaMin=GpuReal(c.omegaMin);
    s->sstWallTreatment=wallTreatment;
    s->sstWallKappa=GpuReal(c.wallKappa);
    s->sstWallE=GpuReal(c.wallE);
    s->sstWallCmu=GpuReal(c.wallCmu);
    s->sstConfigured=1;

    const size_t nc=static_cast<size_t>(s->nCells),nf=static_cast<size_t>(s->nFaces);
    int rc=0;
    if (!retainInventory)
    {
        rc |= copyToDevice(s->k,c.k,nc,"cudaMemcpy SST k");
        rc |= copyToDevice(s->omega,c.omega,nc,"cudaMemcpy SST omega");
    }
    rc |= copyToDevice(s->sstWallDistance,c.wallDistance,nc,"cudaMemcpy SST wallDistance");
    rc |= copyToDevice(s->sstWallOwnerFace,c.wallOwnerFace,nc,"cudaMemcpy SST wall owners");
    if(nf>size_t(s->nInternalFaces))
        rc |= copyToDevice(s->sstBoundaryTreatment,c.boundaryTreatment,nf-s->nInternalFaces,"cudaMemcpy SST face treatment");
    rc |= copyToDevice(s->sstBoundaryKMode,c.boundaryKMode,nf,"cudaMemcpy SST boundaryKMode");
    rc |= copyToDevice(s->sstBoundaryOmegaMode,c.boundaryOmegaMode,nf,"cudaMemcpy SST boundaryOmegaMode");
    rc |= copyToDevice(s->sstBoundaryK,c.boundaryK,nf,"cudaMemcpy SST boundaryK");
    rc |= copyToDevice(s->sstBoundaryOmega,c.boundaryOmega,nf,"cudaMemcpy SST boundaryOmega");
    if (rc || syncSstConfiguration(s,"cudaMemcpy SST configuration",retainInventory))
        return configurationFailed();

    invalidateSharedGasConfiguration(s);
    if (retainInventory && previousKappa==s->sstWallKappa && previousE==s->sstWallE) return 0;
    const int block=retainInventory?1:s->fixedCellBlockThreads;
    const int grid=retainInventory?1:(s->nCells+block-1)/block;
    initialiseSstConservativeStateKernel<<<grid,block>>>(s->deviceState,!retainInventory);
    cudaError_t err=cudaGetLastError();
    if (err==cudaSuccess) err=cudaDeviceSynchronize();
    if (err==cudaSuccess)
    {
        err=s->diagnosticOwner->observeCompletedWork();
        if (s->diagnosticOwner->dispatchPending()) return configurationFailed();
    }
    if (err==cudaSuccess)
    {
        const size_t first=offsetof(DeviceState,sstJayatillekeP);
        const size_t last=offsetof(DeviceState,sstThermalYPlus)+sizeof(s->sstThermalYPlus);
        err=cudaMemcpy(reinterpret_cast<unsigned char*>(s)+first,
            reinterpret_cast<const unsigned char*>(s->deviceState)+first,
            last-first,cudaMemcpyDeviceToHost);
    }
    if (err!=cudaSuccess)
    {
        setLastError("initialiseSstConservativeStateKernel",err);
        return configurationFailed();
    }
    return 0;
}
