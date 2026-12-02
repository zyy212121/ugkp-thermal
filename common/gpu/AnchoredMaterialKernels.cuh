#pragma once
#include "AnchoredRadiationSnapshot.cuh"
#include "AnchoredRadiationDerivatives.H"
#include "AnchoredRadiationLinearization.H"
#include "RadiationMaximum.cuh"
#include "../Diagnostics.H"
namespace ugkp { namespace gpu { namespace {
struct AnchorCp {RadiationReal cp;__host__ __device__ RadiationReal enthalpy(RadiationReal t)const{return cp*t;}__host__ __device__ RadiationReal temperature(RadiationReal h)const{return h/cp;}__host__ __device__ RadiationReal enthalpyDerivative(RadiationReal)const{return cp;}};

struct AnchorArrays {RadiationReal *request,*actual,*temperature,*B0,*slope,*plus,*minus,*emission,*feedback,*residual,*relative,*maximum,*fraction;unsigned char *valid,*inDomain;RadiationEnergyDomain<RadiationReal>* domain;RadiationReal cutoff;
 RadiationReal *temperatureGrid=nullptr,*effectiveRelative=nullptr,*allowedResidual=nullptr;
 unsigned char* usedTemperatureGrid=nullptr;RadiationReal relativeTolerance=0;int maximumIterations=0;
};
__global__ void anchorAggregate(RadiationParticleDeviceView p,int n,const RadiationReal* volume,RadiationReal* mass,RadiationReal* t,RadiationReal* diameter,RadiationReal* eps,MieOpticalTableView table,RadiationReal cutoff){int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;const auto m=p.mass[c];mass[c]=m;t[c]=m>0?p.temperatureMass[c]/m:p.minimumTemperature;diameter[c]=m>0?p.diameterMass[c]/m:0;eps[c]=volume[c]>0&&p.materialDensity>0?m/(volume[c]*p.materialDensity):0;if(eps[c]>cutoff&&diameter[c]>0&&std::isfinite(diameter[c]))diameter[c]=fmin(table.diameter[table.diameters-1],fmax(table.diameter[0],diameter[c]));}
__global__ void anchorDirectory(ParticleRadiationResponseView borrowed,int cells,const int* fallback,int* offsets){auto v=resolveParticleRadiationResponse(borrowed);int c=blockIdx.x*blockDim.x+threadIdx.x;if(c<=cells)offsets[c]=v.cellOffsets?v.cellOffsets[c]:fallback[c];}
__global__ void anchorLumped(int n,const RadiationReal* mass,const RadiationReal* t,int* offsets,RadiationEntryParticle<GpuReal>* entries){int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>n)return;offsets[c]=c;if(c==n)return;RadiationEntryParticle<GpuReal> a{};a.mass=mass[c];a.thermal.temperature=t[c];a.eligible=mass[c]>0;entries[c]=a;}
__device__ RadiationReal anchorKappa(MieOpticalTableView table,RadiationReal eps,RadiationReal d,RadiationReal t,RadiationReal cutoff){if(!(eps>cutoff)||!(d>0))return 0;return RadiationReal(3)*eps*mieBilinear(table.absorption,table.temperatures,mieLogBracket(table.diameter,table.diameters,d),mieLinearBracket(table.temperature,table.temperatures,t))/(RadiationReal(2)*d);}
template<class Law,class Entries> __device__ void anchorInitCell(int c,Law law,Entries entries,int count,RadiationReal lo,RadiationReal hi,RadiationReal dt,MieOpticalTableView table,RadiationDeviceView v,AnchorArrays a,ugkwp::ParticleCaloric coldCaloric={}){
 AnchoredParticleRadiationResponse<RadiationReal,Law,Entries> r{entries,count,lo,hi,law,coldCaloric};auto domain=r.domain();a.domain[c]=domain;const auto t=domain.mass>0?domain.entryTemperature:v.temperature[c];a.temperature[c]=t;a.request[c]=a.actual[c]=a.fraction[c]=0;
 auto plus=bandEmissionDerivative(table.temperature,table.band,table.temperatures,t,true),minus=bandEmissionDerivative(table.temperature,table.band,table.temperatures,t,false);auto dp=anchoredTemperatureDerivative(r,true),dm=anchoredTemperatureDerivative(r,false);
 a.B0[c]=plus.B;a.plus[c]=dp.available?plus.derivative*dp.derivative:0;a.minus[c]=dm.available?minus.derivative*dm.derivative:0;a.slope[c]=a.plus[c];auto l=linearizeAnchoredRadiation(RadiationReal(0),plus.B,plus.B,a.slope[c],dt,v.volume[c]*anchorKappa(table,v.epsilon[c],v.diameter[c],t,a.cutoff));a.emission[c]=l.linearizedEmission;a.feedback[c]=l.thermalFeedback;a.residual[c]=a.relative[c]=0;a.valid[c]=l.valid;a.inDomain[c]=1;
 const auto initial=r.evaluate(RadiationReal(0),domain);a.temperatureGrid[c]=initial.temperatureGridAllowance;a.effectiveRelative[c]=a.allowedResidual[c]=0;a.usedTemperatureGrid[c]=0;
}
__global__ void anchorInitialize(int n,bool parcels,RadiationReal cp,const RadiationEntryParticle<GpuReal>* entries,
 const int* offsets,RadiationReal lo,RadiationReal hi,RadiationReal dt,MieOpticalTableView table,RadiationDeviceView v,AnchorArrays a,ParticleRadiationResponseView response){
 const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;
 const int count=offsets[c+1]-offsets[c];entries+=offsets[c];
 if(parcels)anchorInitCell(c,ugkwp::ParticleCaloric{},entries,count,lo,hi,dt,table,v,a,
     resolveParticleRadiationResponse(response).coldProfiles.caloric);
 else anchorInitCell(c,AnchorCp{cp},entries,count,lo,hi,dt,table,v,a);
}
struct MaterialTrial {
    RadiationReal request,actual,temperature,fraction,grid;
    MaterialRadiationResidual<RadiationReal> residual{};
    MaterialConvergenceAssessment<RadiationReal> assessment{};
    AnchoredRadiationLinearization<RadiationReal> linearization{};
};

template<class Law,class Entries> __device__ void anchorUpdateCell(
    int c,Law law,Entries entries,int count,RadiationReal lo,RadiationReal hi,RadiationReal dt,
    MieOpticalTableView table,RadiationThermalIterationDeviceView v,AnchorArrays a,
    diagnostics::DeviceContext* context,ugkwp::ParticleCaloric coldCaloric={})
{
    using Real=RadiationReal;
    AnchoredParticleRadiationResponse<Real,Law,Entries> response{entries,count,lo,hi,law,coldCaloric};
    const auto domain=a.domain[c];
    const Real G=v.incident[c],incidentLow=v.incidentLow?v.incidentLow[c]:Real(0);
    const bool heating=CompensatedValue<Real>{G,incidentLow}.shifted(-a.B0[c]).high>=0;
    const Real sideSlope=heating?a.plus[c]:a.minus[c];

    auto assess=[&](MaterialTrial& trial){
        const auto B=bandEmissionDerivative(table.temperature,table.band,table.temperatures,trial.temperature,heating);
        const Real k=anchorKappa(table,v.epsilon[c],v.diameter[c],trial.temperature,a.cutoff);
        trial.residual=materialRadiationResidual(trial.actual,B.B,k,v.volume[c],G,dt,Real(0),incidentLow,B.BLow);
        trial.assessment=assessMaterialPublication(trial.actual,trial.residual.requestedByPhysics,trial.grid,a.relativeTolerance);
        trial.linearization=linearizeAnchoredRadiation(trial.actual,B.B,a.B0[c],sideSlope,dt,k*v.volume[c]);
        return B.valid && trial.residual.valid && trial.assessment.valid && trial.linearization.valid;
    };

    MaterialTrial trial{a.request[c],a.actual[c],a.temperature[c],a.fraction[c],a.temperatureGrid[c]};
    bool valid=assess(trial);
    MaterialTrial best=trial;
    Real negative=0,positive=0;
    bool haveNegative=false,havePositive=false;
    a.inDomain[c]=1;
    // At fixed incident intensity the published heat can be a staircase. Keep a
    // valid state within the configured tolerance; bracket a crossing in the
    // requested energy when a Newton step skips a representable temperature.
    for(int step=0;valid && !best.assessment.accepted && step<a.maximumIterations && domain.mass>0;++step){
        if(trial.residual.residual<0){negative=trial.request;haveNegative=true;}
        else {positive=trial.request;havePositive=true;}
        Real next=trial.request-trial.linearization.f*trial.residual.residual;
        if(!std::isfinite(next)){valid=false;break;}
        if(haveNegative&&havePositive){
            const Real lower=fmin(negative,positive),upper=fmax(negative,positive);
            next=lower+(upper-lower)*Real(0.5);
            if(!(next>lower && next<upper))break;
        }else{
            if(!domain.contains(next))a.inDomain[c]=0;
            next=fmin(domain.upper,fmax(domain.lower,next));
            if(next==trial.request)break;
        }
        const auto sample=response.evaluate(next,domain);
        valid=sample.withinDomain&&sample.publicationValid;
        if(!valid)break;
        trial={next,sample.actualEnergy,sample.temperature,sample.fraction,sample.temperatureGridAllowance};
        valid=assess(trial);
        if(valid && trial.assessment.effectiveNormalized<best.assessment.effectiveNormalized)best=trial;
    }
    a.request[c]=best.request;a.actual[c]=best.actual;a.temperature[c]=best.temperature;
    a.fraction[c]=best.fraction;a.temperatureGrid[c]=best.grid;
    a.slope[c]=best.linearization.b;a.emission[c]=best.linearization.linearizedEmission;
    a.feedback[c]=best.linearization.thermalFeedback;
    a.residual[c]=best.residual.residual;a.relative[c]=best.residual.normalized;
    a.allowedResidual[c]=best.assessment.allowedResidual;a.usedTemperatureGrid[c]=best.assessment.usedTemperatureGrid;
    a.effectiveRelative[c]=best.assessment.effectiveNormalized;a.valid[c]=valid;
    if(!valid){
        using namespace diagnostics;
        const bool finite=std::isfinite(trial.temperature)&&std::isfinite(trial.actual)&&std::isfinite(trial.residual.residual);
        recordFatal(context,makeRecord(finite?Code::InvalidPhysicalState:Code::NonFinite,37001,0,0,
            EntityKind::Cell,c,-1,trial.residual.residual,0,0,Quantity::InternalEnergy));
        a.relative[c]=a.effectiveRelative[c]=Real(INFINITY);
    }
}
struct AnchorWindowDescriptor {
 int cells=0;bool parcels=false;
 RadiationReal cp=0,minimum=0,maximum=0,dt=0;
 const RadiationEntryParticle<GpuReal>* entries=nullptr;
 const int* offsets=nullptr;
 MieOpticalTableView table{};
 AnchorArrays arrays{};
 const double* deviceElapsed=nullptr;
 diagnostics::DeviceContext* diagnostics=nullptr;
 ParticleRadiationResponseView residentEntries{};
 const int* residentIndices=nullptr;
};
struct ResidentAnchorEntries {
 ParticleRadiationResponseView view;
 const int* indices;
 int begin;
 __host__ __device__ RadiationEntryParticle<GpuReal> operator[](int i)const{
     const int slot=begin+i;
     return readRadiationEntry(view,ugkp::particleDirectorySlot(indices,slot));
 }
};
__device__ ResidentAnchorEntries residentAnchorEntries(const AnchorWindowDescriptor& w,int begin){
 const auto view=resolveParticleRadiationResponse(w.residentEntries);
 return {view,radiationDirectoryIndices(view,w.residentIndices),begin};
}
__global__ void anchorInitializeWindow(const AnchorWindowDescriptor* window,RadiationDeviceView v){
 const auto& w=*window;const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=w.cells)return;
 const RadiationReal dt=w.deviceElapsed?RadiationReal(*w.deviceElapsed):w.dt;
 const int begin=w.offsets[c],count=w.offsets[c+1]-begin;
 if(w.residentEntries.enabled){
     const auto entries=residentAnchorEntries(w,begin);
     anchorInitCell(c,ugkwp::ParticleCaloric{},entries,count,w.minimum,w.maximum,dt,w.table,v,w.arrays,entries.view.coldProfiles.caloric);
 }else
     anchorInitCell(c,AnchorCp{w.cp},w.entries+begin,count,w.minimum,w.maximum,dt,w.table,v,w.arrays);
}
__global__ void anchorUpdate(const AnchorWindowDescriptor* window,RadiationThermalIterationDeviceView v){
 const auto& w=*window;const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=w.cells)return;
 const RadiationReal dt=w.deviceElapsed?RadiationReal(*w.deviceElapsed):w.dt;
 const int begin=w.offsets[c],count=w.offsets[c+1]-begin;
 if(w.residentEntries.enabled && !w.entries){
     const auto entries=residentAnchorEntries(w,begin);
     anchorUpdateCell(c,ugkwp::ParticleCaloric{},entries,count,w.minimum,w.maximum,dt,w.table,v,w.arrays,w.diagnostics,entries.view.coldProfiles.caloric);
 }else if(w.parcels)
     anchorUpdateCell(c,ugkwp::ParticleCaloric{},w.entries+begin,count,w.minimum,w.maximum,dt,w.table,v,w.arrays,w.diagnostics,
         resolveParticleRadiationResponse(w.residentEntries).coldProfiles.caloric);
 else
     anchorUpdateCell(c,AnchorCp{w.cp},w.entries+begin,count,w.minimum,w.maximum,dt,w.table,v,w.arrays,w.diagnostics);
}

}}}
