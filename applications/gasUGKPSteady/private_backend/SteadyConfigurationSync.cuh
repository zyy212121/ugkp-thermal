#pragma once


template<class T>
int syncSteadyMember(DeviceState* s,T DeviceState::* member,const char* name)
{
    const auto offset=reinterpret_cast<const unsigned char*>(&(s->*member))
        -reinterpret_cast<const unsigned char*>(s);
    const auto error=cudaMemcpy(reinterpret_cast<unsigned char*>(s->deviceState)+offset,
        &(s->*member),sizeof(T),cudaMemcpyHostToDevice);
    if(error!=cudaSuccess){setLastError(name,error);return 1;}
    return 0;
}

int initializeSteadyFluxRoundoff(DeviceState* s)
{
    const size_t elements=size_t(5+ugkwp::compiledGasSpecies)*s->nCells;
    if(!s->steadyFluxRoundoff && allocate(s->steadyFluxRoundoff,elements,"allocate steady flux roundoff"))return 1;
    if(s->hostGasTimeIntegrator!=1 && !s->steadyInitialFluxRoundoff
        && allocate(s->steadyInitialFluxRoundoff,elements,"allocate initial steady flux roundoff"))return 1;
    // Reconfiguration starts a new sequence of pseudo-time updates. RK saves
    // the initial bank before its first stage, so only the live bank needs clearing.
    const auto error=cudaMemset(s->steadyFluxRoundoff,0,elements*sizeof(*s->steadyFluxRoundoff));
    if(error!=cudaSuccess){setLastError("initialize steady flux roundoff",error);return 1;}
    if(syncSteadyMember(s,&DeviceState::steadyFluxRoundoff,"sync steady flux roundoff"))return 1;
    return syncSteadyMember(s,&DeviceState::steadyInitialFluxRoundoff,"sync initial steady flux roundoff");
}
