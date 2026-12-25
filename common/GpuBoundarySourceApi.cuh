#pragma once

extern "C" int ugkwpGpuResidentStrictUploadBoundarySources
(
    void* handle,
    int nBoundarySources,
    const int* sourceCell,
    const int* sourceFace,
    const double* sourcePx,
    const double* sourcePy,
    const double* sourcePz,
    const double* sourceUx,
    const double* sourceUy,
    const double* sourceUz,
    const double* sourceT,
    const double* sourceTheta,
    const double* sourceMassRate, const int* sourceThetaFunction
#if GPU_OPERATOR_THERMAL
    , int diameterRows, const ugkwp::InjectionDiameterKnot* diameterTable
#endif
)
{
    DeviceState* s = asState(handle);
    if(validateState(s,"boundary source upload")
        ||!validBoundarySourceAddressing(*s,nBoundarySources,sourceCell,sourceFace))return 1;

    releaseBoundarySources(s);
    const size_t n = static_cast<size_t>(nBoundarySources);
    if (n == 0)
    {
        return syncDeviceState(s, "cudaMemcpy strict deviceState after empty boundary source upload");
    }

    if(!sourcePx || !sourcePy || !sourcePz || !sourceUx || !sourceUy || !sourceUz
        || !sourceT || !sourceTheta || !sourceMassRate)
    {
        setLastErrorText("null GPU resident boundary source array");
        return 1;
    }
#if GPU_OPERATOR_THERMAL
    if(diameterRows<0 || (diameterRows && !diameterTable)) return 1;
    if(diameterRows)
    {
        const size_t values=size_t(diameterRows);
        if(allocate(s->diameterTable,values,"allocate injection diameter table")
            || copyToDevice(s->diameterTable,diameterTable,values,"upload injection diameter table")) return 1;
        s->diameterRows=diameterRows;
    }
#endif
    const auto upload=[&](auto*& field,const auto* values,const char* name){
        return allocate(field,n,name) || copyToDevice(field,values,n,name);
    };
    if(upload(s->sourceCell,sourceCell,"upload boundary sourceCell"))return 1;
    if(upload(s->sourceFace,sourceFace,"upload boundary sourceFace"))return 1;
    if(upload(s->sourcePx,sourcePx,"upload boundary sourcePx"))return 1;
    if(upload(s->sourcePy,sourcePy,"upload boundary sourcePy"))return 1;
    if(upload(s->sourcePz,sourcePz,"upload boundary sourcePz"))return 1;
    if(upload(s->sourceUx,sourceUx,"upload boundary sourceUx"))return 1;
    if(upload(s->sourceUy,sourceUy,"upload boundary sourceUy"))return 1;
    if(upload(s->sourceUz,sourceUz,"upload boundary sourceUz"))return 1;
    if(upload(s->sourceT,sourceT,"upload boundary sourceT"))return 1;
    if(upload(s->sourceTheta,sourceTheta,"upload boundary sourceTheta"))return 1;
    if(upload(s->sourceMassRate,sourceMassRate,"upload boundary sourceMassRate"))return 1;
    if(sourceThetaFunction && upload(s->sourceThetaFunction,sourceThetaFunction,"upload boundary theta function"))return 1;
    const auto zero=[&](auto*& field,const char* name){
        if(allocate(field,n,name))return 1;
        const auto err=cudaMemset(field,0,n*sizeof(*field));
        if(err!=cudaSuccess){setLastError(name,err);return 1;}
        return 0;
    };
    if(zero(s->sourceResidualMass,"initialize source residual mass")
        || zero(s->particleDynamics.injectionSerial,"initialize particle injection sequence"))return 1;
#if defined(UGKP_DEVELOPMENT_PROBES) && !GPU_OPERATOR_THERMAL
    if(zero(s->sourceInjectedCount,"initialize diagnostic injection count"))return 1;
#endif
    s->nBoundarySources=nBoundarySources;
    s->particlesMayBePresent=true;
    return syncDeviceState(s, "cudaMemcpy strict deviceState after boundary source upload");
}

extern "C" int ugkwpGpuResidentStrictDownloadSourceResidualMass
(
    void* handle,
    int* nSources,
    int maxSources,
    int* sourceFace,
    double* residualMass
)
{
    DeviceState* s = asState(handle);
    if (validateState(s, "source residual download") != 0) return 1;
    const auto invalid=[&](const char* reason){
        using namespace ugkp::diagnostics;
        if(s->diagnosticOwner)s->diagnosticOwner->recordHostFatal(makeRecord(
            Code::InputData,42004,42,0,EntityKind::None,-1,-1,maxSources,s->nBoundarySources,0,Quantity::Index));
        setLastErrorText(reason);
        return 1;
    };
    if(!nSources || maxSources<0 || s->nBoundarySources<0)
        return invalid("invalid source residual count or destination capacity");
    *nSources=s->nBoundarySources;
    if(maxSources==0 || s->nBoundarySources==0)return 0;
    if(maxSources<s->nBoundarySources || !sourceFace || !residualMass)
        return invalid("insufficient source residual download buffers");
    const size_t n = static_cast<size_t>(s->nBoundarySources);
    int rc = 0;
    rc |= copyToHost(sourceFace, s->sourceFace, n, "cudaMemcpy strict sourceFace restart");
    rc |= copyToHost(residualMass, s->sourceResidualMass, n, "cudaMemcpy strict source residual restart");
    return s->diagnosticOwner->completeReadback(rc == 0 ? 0 : 1, n != 0);
}

extern "C" int ugkwpGpuResidentStrictUploadSourceResidualMass
(
    void* handle,
    int nSources,
    const int* sourceFace,
    const double* residualMass
)
{
    DeviceState* s = asState(handle);
    if (validateState(s, "source residual upload") != 0)
    {
        return 1;
    }
    (void)sourceFace;
    if(nSources<0 || nSources>s->nBoundarySources || (nSources && !residualMass))
    {
        setLastErrorText("invalid source residual upload buffer");
        return 1;
    }
    return copyToDevice
    (
        s->sourceResidualMass,
        residualMass,
        static_cast<size_t>(nSources),
        "cudaMemcpy strict source residual upload"
    );
}
