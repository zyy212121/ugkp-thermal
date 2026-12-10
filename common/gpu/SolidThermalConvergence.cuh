#pragma once
using ThermalScalar=decltype(SolidThermalConvergence::temperatureChange);
__device__ void mergeConvergence(SolidThermalConvergence& a,const SolidThermalConvergence& b){
    a.cellChanged=a.cellChanged||b.cellChanged;
    a.boundaryChanged=a.boundaryChanged||b.boundaryChanged;
    a.enthalpyChange.merge(b.enthalpyChange);a.externalEnergy.merge(b.externalEnergy);a.interfaceEnergy.merge(b.interfaceEnergy);
    a.temperatureChange=std::fmax(a.temperatureChange,b.temperatureChange);a.surfaceChange=std::fmax(a.surfaceChange,b.surfaceChange);
    a.surfaceFluxChange=std::fmax(a.surfaceFluxChange,b.surfaceFluxChange);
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
    values[threadIdx.x]=v;__syncthreads();
    for(int active=blockDim.x;active>1;active=(active+1)/2){const int offset=(active+1)/2;if(threadIdx.x<active-offset)mergeConvergence(values[threadIdx.x],values[threadIdx.x+offset]);__syncthreads();}
    if(!threadIdx.x)partial[blockIdx.x]=values[0];
}
__global__ void thermalConvergenceFinish(int count,const SolidThermalConvergence* partial,SolidThermalConvergence* result){
    extern __shared__ __align__(16) unsigned char storage[];auto* values=reinterpret_cast<SolidThermalConvergence*>(storage);SolidThermalConvergence v;
    for(int i=threadIdx.x;i<count;i+=blockDim.x)mergeConvergence(v,partial[i]);values[threadIdx.x]=v;__syncthreads();
    for(int active=blockDim.x;active>1;active=(active+1)/2){const int offset=(active+1)/2;if(threadIdx.x<active-offset)mergeConvergence(values[threadIdx.x],values[threadIdx.x+offset]);__syncthreads();}
    if(!threadIdx.x)*result=values[0];
}
