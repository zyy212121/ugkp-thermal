#pragma once
#include "AnchoredRadiationSnapshot.cuh"
#include "AnchoredRadiationDerivatives.H"
#include "AnchoredRadiationLinearization.H"
#include "RadiationMaximum.cuh"
#include "../Diagnostics.H"
#include "../GpuTaskDispatch.cuh"
#include "../GpuHardwareReductionTile.cuh"
#include <type_traits>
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

// One queue per material, independent of the transport directory and its lifetime.
// Fill from both ends so the longest rows start first without a sort or scan.
struct AnchorQueue {
    static constexpr int counters=3;
    int *cursor,*regularCount,*priorityCount,*cells;
    int workers;
};
struct AnchorDispatch : SerialAnchorSum {
    AnchorQueue queue;
    const AnchorWindowDescriptor& window;
    __device__ bool defer(int c,int count)const {
        if(count<int(blockDim.x))return false;
        const int tile=hardwareReductionTile(window.offsets[window.cells],int(blockDim.x),queue.workers,1);
        const int slot=count>tile ? window.cells-1-GpuTaskCursor{queue.priorityCount}.reserve()
                                  : GpuTaskCursor{queue.regularCount}.reserve();
        queue.cells[slot]=c;
        return true;
    }
};

// All lanes need the same compensated result before choosing the next trial.
// The first barrier in each reduction also protects the preceding broadcast.
struct BlockAnchorSum {
    int rank,width;
    using Value=CompensatedValue<RadiationReal>;
    __device__ static Value* storage(){
        extern __shared__ __align__(16) unsigned char anchorStorage[];
        return reinterpret_cast<Value*>(anchorStorage);
    }
    template<class... Values>
    __host__ __device__ void combine(bool& valid,Values&... values)const {
#ifdef __CUDA_ARCH__
        auto* sums=storage();
        valid=__syncthreads_and(valid);
        int j=0;
        ((sums[(j++)*width+rank]=values),...);
        __syncthreads();
        for(int n=width;n>1;n=(n+1)/2){
            const int other=rank+(n+1)/2;
            if(other<n){
                #pragma unroll
                for(int k=0;k<int(sizeof...(Values));++k)
                    sums[k*width+rank].add(sums[k*width+other]);
            }
            __syncthreads();
        }
        j=0;
        ((values=sums[(j++)*width]),...);
#endif
    }
    // The original slope uses ordinary, order-dependent addition. Compute
    // costly per-particle terms in parallel, then add them in directory order.
    template<class Real,class Term>
    __host__ __device__ Real orderedSum(int count,Term term,bool& valid)const {
        Real total=0;
#ifdef __CUDA_ARCH__
        auto* values=reinterpret_cast<Real*>(storage());
        for(int begin=0;begin<count;){
            const int n=min(count-begin,width);
            const Real value=rank<n?term(begin+rank,valid):Real(0);
            __syncthreads();
            values[rank]=value;
            __syncthreads();
            if(!rank)for(int i=0;i<n;++i)total+=values[i];
            begin+=n;
        }
        valid=__syncthreads_and(valid);
        if(!rank)values[0]=total;
        __syncthreads();
        total=values[0];
#endif
        return total;
    }
};

template<class Sum,class Response> __device__ void anchorInitCell(
    Sum sum,int c,const Response& r,RadiationReal dt,MieOpticalTableView table,
    RadiationDeviceView v,AnchorArrays a)
{
    if constexpr(std::is_same_v<Sum,AnchorDispatch>){
        if(sum.defer(c,r.count))return;
    }
    const auto domain=r.domain(sum);
    const auto dp=anchoredTemperatureDerivative(r,true,domain,sum);
    const auto dm=anchoredTemperatureDerivative(r,false,domain,sum);
    const auto initial=r.evaluate(RadiationReal(0),domain,sum);
    if(sum.rank)return;
    const auto t=domain.mass>0?domain.entryTemperature:v.temperature[c];
    const auto plus=bandEmissionDerivative(table.temperature,table.band,table.temperatures,t,true);
    const auto minus=bandEmissionDerivative(table.temperature,table.band,table.temperatures,t,false);
    a.domain[c]=domain;
    a.temperature[c]=t;a.request[c]=a.actual[c]=a.fraction[c]=0;
    a.B0[c]=plus.B;
    a.plus[c]=dp.available?plus.derivative*dp.derivative:0;
    a.minus[c]=dm.available?minus.derivative*dm.derivative:0;
    a.slope[c]=a.plus[c];
    const auto l=linearizeAnchoredRadiation(RadiationReal(0),plus.B,plus.B,a.slope[c],dt,
        v.volume[c]*anchorKappa(table,v.epsilon[c],v.diameter[c],t,a.cutoff));
    a.emission[c]=l.linearizedEmission;a.feedback[c]=l.thermalFeedback;
    a.residual[c]=a.relative[c]=0;a.valid[c]=l.valid;a.inDomain[c]=1;
    a.temperatureGrid[c]=initial.temperatureGridAllowance;
    a.effectiveRelative[c]=a.allowedResidual[c]=0;a.usedTemperatureGrid[c]=0;
}

struct MaterialTrial {
    RadiationReal request,actual,temperature,fraction,grid;
    MaterialRadiationResidual<RadiationReal> residual{};
    MaterialConvergenceAssessment<RadiationReal> assessment{};
    AnchoredRadiationLinearization<RadiationReal> linearization{};
};

template<class Sum,class Response> __device__ void anchorUpdateCell(
    Sum sum,int c,Response response,RadiationReal dt,MieOpticalTableView table,
    RadiationThermalIterationDeviceView v,AnchorArrays a,diagnostics::DeviceContext* context)
{
    using Real=RadiationReal;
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
    // Accepted rows publish here. Only rows requiring a particle scan are
    // replayed by a worker, which owns all subsequent trials for that cell.
    if constexpr(std::is_same_v<Sum,AnchorDispatch>){
        if(valid && !trial.assessment.accepted && a.maximumIterations>0 && domain.mass>0
            && sum.defer(c,response.count))return;
    }
    const bool unchanged=trial.assessment.accepted;
    MaterialTrial best=trial;
    Real negative=0,positive=0;
    bool haveNegative=false,havePositive=false;
    bool inDomain=true;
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
            if(!domain.contains(next))inDomain=false;
            next=fmin(domain.upper,fmax(domain.lower,next));
            if(next==trial.request)break;
        }
        const auto sample=response.evaluate(next,domain,sum);
        valid=sample.withinDomain&&sample.publicationValid;
        if(!valid)break;
        trial={next,sample.actualEnergy,sample.temperature,sample.fraction,sample.temperatureGridAllowance};
        valid=assess(trial);
        if(valid && trial.assessment.effectiveNormalized<best.assessment.effectiveNormalized)best=trial;
    }
    // Finish reading the old trial in every lane before publishing in place.
    if(sum.width>1)__syncthreads();
    if(sum.rank)return;
    a.inDomain[c]=inDomain;
    a.request[c]=best.request;a.actual[c]=best.actual;a.temperature[c]=best.temperature;
    a.fraction[c]=best.fraction;a.temperatureGrid[c]=best.grid;
    a.slope[c]=best.linearization.b;a.emission[c]=best.linearization.linearizedEmission;
    a.feedback[c]=best.linearization.thermalFeedback;
    if(v.plateauLinearization && *v.plateauLinearization && best.assessment.accepted)
        a.feedback[c]=unchanged ? Real(0) : Real(0.5)*best.linearization.thermalFeedback;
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

template<class Sum,class View>
__device__ void anchorRow(Sum sum,int c,const AnchorWindowDescriptor& w,View v){
    const int begin=w.offsets[c],count=w.offsets[c+1]-begin;
    const RadiationReal dt=w.deviceElapsed?RadiationReal(*w.deviceElapsed):w.dt;
    auto apply=[&](auto team,auto law,auto entries,ugkwp::ParticleCaloric cold){
        using Response=AnchoredParticleRadiationResponse<RadiationReal,decltype(law),decltype(entries)>;
        const Response r{entries,count,w.minimum,w.maximum,law,cold};
        if constexpr(std::is_same_v<View,RadiationDeviceView>)
            anchorInitCell(team,c,r,dt,w.table,v,w.arrays);
        else
            anchorUpdateCell(team,c,r,dt,w.table,v,w.arrays,w.diagnostics);
    };
    if constexpr(std::is_same_v<Sum,AnchorDispatch>){
        if(!w.parcels){
            apply(SerialAnchorSum{},AnchorCp{w.cp},w.entries+begin,{});
            return;
        }
    }
    if(!w.entries){
        const auto entries=residentAnchorEntries(w,begin);
        apply(sum,ugkwp::ParticleCaloric{},entries,entries.view.coldProfiles.caloric);
    }else{
        apply(sum,ugkwp::ParticleCaloric{},w.entries+begin,
            resolveParticleRadiationResponse(w.residentEntries).coldProfiles.caloric);
    }
}

template<class View>
__global__ void anchorDispatch(const AnchorWindowDescriptor* w,View v,AnchorQueue queue){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c<w->cells)anchorRow(AnchorDispatch{{},queue,*w},c,*w,v);
}

template<class View> struct AnchorOperation {
    const AnchorWindowDescriptor* window;
    View view;
    int priority;
    int* cell;
    __device__ bool prepare(AnchorQueue& queue,int task){
        *cell=queue.cells[task<priority?window->cells-1-task:task-priority];
        return true;
    }
    __device__ void execute(AnchorQueue&,int){
        anchorRow(BlockAnchorSum{int(threadIdx.x),int(blockDim.x)},*cell,*window,view);
    }
};

template<class View>
__global__ void anchorWorkers(const AnchorWindowDescriptor* w,View v,AnchorQueue queue){
    __shared__ int cell;
    const int priority=*queue.priorityCount;
    const int count=priority+*queue.regularCount;
    if(int(blockIdx.x)>=count)return;
    AnchorOperation<View> operation{w,v,priority,&cell};
    runGpuBlockQueue({queue.cursor},count,queue,operation);
}

}}}
