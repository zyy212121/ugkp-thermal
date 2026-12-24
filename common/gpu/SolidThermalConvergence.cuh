#pragma once
using ThermalScalar=decltype(SolidThermalConvergence::temperatureChange);
__device__ void mergeConvergence(SolidThermalConvergence& a,const SolidThermalConvergence& b){
    a.cellChanged=a.cellChanged||b.cellChanged;
    a.boundaryChanged=a.boundaryChanged||b.boundaryChanged;
    a.enthalpyChange.merge(b.enthalpyChange);a.externalEnergy.merge(b.externalEnergy);a.interfaceEnergy.merge(b.interfaceEnergy);
    a.temperatureChange=std::fmax(a.temperatureChange,b.temperatureChange);a.surfaceChange=std::fmax(a.surfaceChange,b.surfaceChange);
    a.surfaceFluxChange=std::fmax(a.surfaceFluxChange,b.surfaceFluxChange);
}
__device__ void mergeConvergence(SolidContactConvergence& a,const SolidContactConvergence& b){
    a.temperatureChange=std::fmax(a.temperatureChange,b.temperatureChange);
    a.energyDifference+=b.energyDifference;
    a.energyScale+=b.energyScale;
}

template<class State>
__device__ inline void reduceConvergence(State* values,State v,State* target){
    const int lane=threadIdx.x;
    values[lane]=v;
    __syncthreads();
    int active=blockDim.x;
    while(active>32){
        const int offset=(active+1)/2;
        if(lane<active-offset)mergeConvergence(values[lane],values[lane+offset]);
        __syncthreads();
        active=offset;
    }
    if(lane<32){
        const unsigned mask=blockDim.x<32 ? (0xffffffffu>>(32-blockDim.x)) : 0xffffffffu;
        while(active>1){
            const int offset=(active+1)/2;
            if(lane<active-offset)mergeConvergence(values[lane],values[lane+offset]);
            __syncwarp(mask);
            active=offset;
        }
        if(lane==0)*target=values[0];
    }
}

__global__ void thermalConvergenceParts(int cells,int surfaces,int boundary,const ThermalPropertyResult* properties,const ThermalScalar* volume,
    const int* surfaceIndex,const ThermalScalar* flux,const ThermalScalar* temperature,ThermalScalar* previous,const ThermalScalar* gradient,
    const ThermalScalar* energy,const ThermalScalar* area,const ThermalScalar* appliedConductivity,ThermalScalar interval,SolidThermalConvergence* partial,const double* deviceInterval=nullptr,FixedGradientBoundary prescribedBoundary={}){
    if(deviceInterval)interval=static_cast<ThermalScalar>(*deviceInterval);
    extern __shared__ __align__(16) unsigned char storage[];auto* values=reinterpret_cast<SolidThermalConvergence*>(storage);const int i=blockIdx.x*blockDim.x+threadIdx.x;SolidThermalConvergence v;
    if(i<cells){
        const auto value=properties[surfaces+i];
        thermal::energyBalance::addProduct(v.enthalpyChange,volume[i],value.energy);
        v.temperatureChange=value.relativeChange;v.cellChanged=value.temperatureChanged;
    }
    if(i<boundary){const int source=surfaceIndex[i];
        if(source==-2)thermal::energyBalance::addOutwardFlux(v.externalEnergy,interval,flux[i]);
        else v.interfaceEnergy.add(energy[i]);
        const auto* state=prescribedBoundary.face(i);
        v.boundaryChanged=state
            ?state->temperature.high!=state->previousTemperature.high||state->temperature.low!=state->previousTemperature.low
            :temperature[i]!=previous[i];
        if(source>=0){
            FixedGradientFace scalarState;
            if(!state){
                scalarState.temperature={temperature[i],0};scalarState.previousTemperature={previous[i],0};
                scalarState.conductivity={properties[source].conductivity,0};
                scalarState.appliedConductivity={appliedConductivity[i],0};scalarState.gradient={gradient[i],0};
                state=&scalarState;
            }
            v.surfaceChange=state->temperatureChange();
            const auto* gradientEnergy=prescribedBoundary.gradientEnergy?prescribedBoundary.gradientEnergy:energy;
            v.surfaceFluxChange=state->fluxChange(gradientEnergy[i]/(area[i]*interval));
        }
        previous[i]=temperature[i];}
    reduceConvergence(values,v,partial+blockIdx.x);
}
__global__ void thermalConvergenceFinish(int count,const SolidThermalConvergence* partial,SolidThermalConvergence* result){
    extern __shared__ __align__(16) unsigned char storage[];auto* values=reinterpret_cast<SolidThermalConvergence*>(storage);SolidThermalConvergence v;
    for(int i=threadIdx.x;i<count;i+=blockDim.x)mergeConvergence(v,partial[i]);
    reduceConvergence(values,v,result);
}

__device__ inline GpuReal relativeContactTemperature(GpuReal current,GpuReal previous){
    const GpuReal scale=std::fmax(GpuReal(1),std::fmax(std::fabs(current),std::fabs(previous)));
    return std::fabs(current-previous)/scale;
}

__global__ void contactConvergenceParts(int primary,int auxiliary,
    const GpuReal* primaryT,const GpuReal* auxiliaryT,
    const GpuReal* previousPrimary,const GpuReal* previousAuxiliary,
    const GpuReal* energy,GpuReal* previousEnergy,SolidContactConvergence* parts){
    extern __shared__ __align__(16) unsigned char storage[];
    auto* values=reinterpret_cast<SolidContactConvergence*>(storage);
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    SolidContactConvergence v{0,0,0};
    if(i<primary)v.temperatureChange=relativeContactTemperature(primaryT[i],previousPrimary[i]);
    if(i<auxiliary){
        v.temperatureChange=std::fmax(v.temperatureChange,relativeContactTemperature(auxiliaryT[i],previousAuxiliary[i]));
        v.energyDifference=std::fabs(energy[i]-previousEnergy[i]);
        v.energyScale=std::fabs(energy[i]);
        previousEnergy[i]=energy[i];
    }
    reduceConvergence(values,v,parts+blockIdx.x);
}

__global__ void contactConvergenceFinish(int count,const SolidContactConvergence* parts,
    SolidContactConvergence* output){
    extern __shared__ __align__(16) unsigned char storage[];
    auto* values=reinterpret_cast<SolidContactConvergence*>(storage);
    SolidContactConvergence v{0,0,GpuReal(threadIdx.x==0)};
    for(int i=threadIdx.x;i<count;i+=blockDim.x)mergeConvergence(v,parts[i]);
    reduceConvergence(values,v,output);
}
