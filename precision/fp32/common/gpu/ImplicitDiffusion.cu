#include "WorkPlan.H"
#include "ThermalCoordinateMath.cuh"
#include "../thermal/SolidEnergyBalance.H"
#include <cstring>
#include "ImplicitDiffusion.H"
#include "PhysicalDiffusionOperator.cuh"
#include "ThermalFieldOperators.H"
#include "ResidentConductivity.H"
#include "ThermalGradientKernels.cuh"
#include <cuda_runtime.h>
#include "PinnedTransferQueue.cuh"
#include <algorithm>
#include <stdexcept>
#include <string>
namespace ugkp { namespace gpu { namespace {
void checked(cudaError_t code){if(code!=cudaSuccess)throw std::runtime_error(std::string("CUDA implicit diffusion: ")+cudaGetErrorString(code));}
template<class T> struct Array {
    T* ptr=nullptr;std::size_t capacity=0;
    ~Array(){if(ptr)cudaFree(ptr);}
    void reserve(std::size_t n){if(n<=capacity)return;T* next=nullptr;checked(cudaMalloc(reinterpret_cast<void**>(&next),n*sizeof(T)));if(ptr)cudaFree(ptr);ptr=next;capacity=n;}
    template<class Host> void upload(const std::vector<Host>& input,PinnedTransferQueue& queue){reserve(input.size());queue.uploadConverted(ptr,input.data(),input.size());}
    template<class Host> void download(std::vector<Host>& output,int n,PinnedTransferQueue& queue){output.resize(n);queue.downloadConverted(output.data(),ptr,n);}
};
__global__ void residentTemperatureFaces(int nf,int ni,const int* owner,const int* neighbour,
    const GpuReal* temperature,const GpuReal* weight,const int* boundaryNeighbour,
    const GpuReal* valueInternal,const GpuReal* valueBoundary,const GpuReal* jump,GpuReal* faceTemperature,GpuReal origin=0,const GpuReal* anchors=nullptr){
    const int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=nf)return;
    if(anchors){
        const int cell=owner[f];
        const int other=f<ni?neighbour[f]:boundaryNeighbour[f-ni];
        if(other>=0){
            const GpuReal difference=thermalCoordinate::difference(anchors,temperature,other,cell);
            const GpuReal jumpValue=f<ni?0:jump[f-ni];
            faceTemperature[f]=thermalLinearInterpolation(GpuReal(0),difference-jumpValue,weight[f],f>=ni);
        }else{
            const int b=f-ni;
            const GpuReal scale=valueInternal[b]-1;
            faceTemperature[f]=scale*temperature[cell]+std::fma(scale,anchors[cell],valueBoundary[b]);
        }
        return;
    }
    const GpuReal own=temperature[owner[f]];
    if(f<ni)faceTemperature[f]=thermalLinearInterpolation(own,temperature[neighbour[f]],weight[f],0);
    else{const int b=f-ni,other=boundaryNeighbour[b];
        faceTemperature[f]=other>=0?thermalLinearInterpolation(own,temperature[other]-jump[b],weight[f],1)
            :thermalCoordinate::faceValue(valueInternal[b],own,valueBoundary[b],origin);}
}
__global__ void residentNormalCorrection(int nf,int ni,const int* owner,const int* neighbour,
    const GpuReal* temperature,const ThermalVector* gradient,const GpuReal* weight,const ThermalVector* area,
    const GpuReal* magnitude,const ThermalVector* direction,const int* boundaryNeighbour,
    const GpuReal* normalInternal,const GpuReal* normalBoundary,const ThermalVector* transform,GpuReal* correction,GpuReal origin=0,const GpuReal* anchors=nullptr){
    const int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=nf)return;
    const int c=owner[f];const auto a=gradient[c];ThermalVector face;
    if(f<ni){const auto b=gradient[neighbour[f]];face={thermalLinearInterpolation(a.x,b.x,weight[f],0),
        thermalLinearInterpolation(a.y,b.y,weight[f],0),thermalLinearInterpolation(a.z,b.z,weight[f],0)};}
    else{const int b=f-ni,other=boundaryNeighbour[b];
        if(other>=0){const auto v=gradient[other];const auto x=transform[3*b],y=transform[3*b+1],z=transform[3*b+2];
            const ThermalVector adjacent{x.x*v.x+y.x*v.y+z.x*v.z,x.y*v.x+y.y*v.y+z.y*v.z,x.z*v.x+y.z*v.y+z.z*v.z};
            face={thermalLinearInterpolation(a.x,adjacent.x,weight[f],1),thermalLinearInterpolation(a.y,adjacent.y,weight[f],1),thermalLinearInterpolation(a.z,adjacent.z,weight[f],1)};
        }else{const auto sf=area[f];const ThermalVector normal{sf.x/magnitude[f],sf.y/magnitude[f],sf.z/magnitude[f]};
            const auto x=transform[3*b],y=transform[3*b+1],z=transform[3*b+2];
            const ThermalVector boundary{x.x*a.x+y.x*a.y+z.x*a.z,x.y*a.x+y.y*a.y+z.y*a.z,x.z*a.x+y.z*a.y+z.z*a.z};
            const GpuReal snGrad=thermalCoordinate::normalGradient(normalInternal[b],temperature[c],normalBoundary[b],anchors?anchors[c]:origin);
            const GpuReal change=snGrad-(normal.x*boundary.x+normal.y*boundary.y+normal.z*boundary.z);
            face={boundary.x+normal.x*change,boundary.y+normal.y*change,boundary.z+normal.z*change};}}
    const auto d=direction[f];correction[f]=d.x*face.x+d.y*face.y+d.z*face.z;
}
__global__ void scatterInterfaceEnergy(int n,const int* boundaryFaces,const GpuReal* incoming,GpuReal* energy){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)energy[boundaryFaces[i]]=incoming[i];
}
__global__ void prescribeEnergyGradient(int nb,const int* selected,const GpuReal* energy,const GpuReal* area,
    const GpuReal* conductivity,GpuReal interval,GpuReal* gradientBoundary,GpuReal* valueBoundary,GpuReal* normalBoundary,const GpuReal* valueDelta,const double* deviceInterval=nullptr,GpuReal* applied=nullptr){
    const int b=blockIdx.x*blockDim.x+threadIdx.x;if(b>=nb||!selected[b])return;
    if(deviceInterval)interval=static_cast<GpuReal>(*deviceInterval);
    if(applied)applied[b]=conductivity[b];
    const GpuReal denominator=area[b]*interval*conductivity[b];
    const GpuReal gradient=energy[b]/denominator;gradientBoundary[b]=gradient;
    if(valueBoundary){valueBoundary[b]=gradient/valueDelta[b];normalBoundary[b]=gradient;}
}
__global__ void faceFactors(int nf,int ni,const GpuReal* gamma,const GpuReal* area,const GpuReal* delta,
    const GpuReal* gradientInternal,const GpuReal* gradientBoundary,const GpuReal* correction,bool corrected,
    GpuReal* upper,GpuReal* internal,GpuReal* boundary,GpuReal* flux){
    const int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=nf)return;
    const GpuReal g=gamma[f]*area[f];
    if(f<ni){if(upper)upper[f]=delta[f]*g;}
    else {const int b=f-ni;internal[b]=g*gradientInternal[b];boundary[b]=(-g)*gradientBoundary[b];}
    flux[f]=corrected?g*correction[f]:0;
}
__global__ void transientCells(int n,const GpuReal* volume,const GpuReal* capacity,const GpuReal* rhs,GpuReal dt,
    bool sourceFromCapacity,GpuReal* diagonal,GpuReal* source,const double* deviceInterval=nullptr){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;
    if(deviceInterval)dt=static_cast<GpuReal>(*deviceInterval);
    const GpuReal weight=capacity[c]/dt;
    const GpuReal forcing=sourceFromCapacity?weight*rhs[c]:rhs[c];
    if(diagonal)diagonal[c]=volume[c]*weight-diagonal[c];
    source[c]=(0-source[c])+volume[c]*forcing;
}
__global__ void negate(int n,GpuReal* field,bool subtractFromZero){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)field[i]=subtractFromZero?0-field[i]:-field[i];
}
__global__ void cellAssembly(int n,int ni,const int* offsets,const int* faces,const int* signs,
    const GpuReal* upper,const GpuReal* flux,const GpuReal* volume,bool corrected,GpuReal* diagonal,GpuReal* source){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;
    GpuReal d=0,sum=0;
    for(int i=offsets[c];i<offsets[c+1];++i){const int f=faces[i];
        if(f<ni&&diagonal)d-=upper[f];
        if(signs[i]>0)sum+=flux[f];else sum-=flux[f];
    }
    if(diagonal)diagonal[c]=d;


    source[c]=corrected?0-volume[c]*(sum/volume[c]):0;
}
__global__ void setPhysicalDiffusionInterval(GpuReal interval,const double* input,GpuReal* output){
    if(!threadIdx.x)*output=input?static_cast<GpuReal>(*input):interval;
}
__global__ void materializePhysicalDiffusion(int n,SparsePhysicalDiffusionValues values,float* diagonal,float* upper){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)diagonal[i]=physicalDiffusionDetail::diagonal(values,i);
    if(i<values.internalFaces)upper[i]=physicalDiffusionDetail::internal(values,i);
}
__global__ void matrixFaceFlux(int nf,int ni,int start,const int* owner,const int* neighbour,
    const GpuReal* upper,const GpuReal* lower,const GpuReal* internal,const GpuReal* boundary,
    const GpuReal* correction,const GpuReal* temperature,const GpuReal* neighbourTemperature,
    const int* coupled,const int* adjacentCells,const GpuReal* jump,GpuReal* output,SparsePhysicalDiffusionValues physical={},GpuReal origin=0,const GpuReal* anchors=nullptr){
    const int i=blockIdx.x*blockDim.x+threadIdx.x,f=i+start;if(f>=nf)return;
    if(anchors){
        const int c=owner[f];
        if(f<ni){
            // The prepared solid diffusion operator has a symmetric internal conductance.
            output[i]=physicalDiffusionDetail::internal(physical,f)*thermalCoordinate::difference(anchors,temperature,neighbour[f],c);
        }else{
            const int b=f-ni,other=adjacentCells[b];
            if(coupled[b]){
                const GpuReal difference=other>=0
                    ?thermalCoordinate::difference(anchors,temperature,c,other)+jump[b]
                    :(anchors[c]-neighbourTemperature[b])+temperature[c];
                const GpuReal bd=physicalDiffusionDetail::boundaryDiagonal(physical,b);
                const GpuReal bs=physicalDiffusionDetail::boundarySource(physical,b);
                output[i]=bd*difference+(bd-bs)*(other>=0?anchors[other]+(temperature[other]-jump[b]):neighbourTemperature[b]);
            }else{
                const GpuReal gradient=thermalCoordinate::normalGradient(physical.gradientInternal[b],
                    temperature[c],physical.gradientBoundary[b],anchors[c]);
                output[i]=-(physical.gamma[f]*physical.area[f])*gradient;
            }
        }
        output[i]+=correction[f];return;
    }
    if(f<ni){const float u=physical.active?physicalDiffusionDetail::internal(physical,f):upper[f];
        const float l=physical.active?u:lower[f];output[i]=thermalCoordinate::internalFlux(u,l,temperature[owner[f]],temperature[neighbour[f]],origin);}
    else {const int b=f-ni;const GpuReal adjacent=adjacentCells[b]>=0?temperature[adjacentCells[b]]-jump[b]:neighbourTemperature[b];
        const GpuReal bs=physical.active?physicalDiffusionDetail::boundarySource(physical,b):boundary[b];
        const GpuReal bd=physical.active?physicalDiffusionDetail::boundaryDiagonal(physical,b):internal[b];
        output[i]=thermalCoordinate::boundaryFlux(bd,bs,temperature[owner[f]],adjacent,coupled[b],adjacentCells[b]>=0,origin);}
    output[i]+=correction[f];
}
}
struct ImplicitDiffusion::Implementation {
    cudaStream_t stream=nullptr;PinnedTransferQueue transfers;int cells=-1,internal=-1;
    std::vector<int> owner,neighbour;
    std::vector<double> cachedVolume,cachedArea,cachedDelta,cachedWeights,cachedRhs,hostSolution,hostAnchor;bool hostSolutionCurrent=false;
    void geometry(Array<GpuReal>& target,std::vector<double>& cache,const std::vector<double>& values){
        if(cache!=values){target.upload(values,transfers);cache=values;}
    }



    template<class T,class Host> void immutableInput(Array<T>& target,std::vector<Host>& cache,const std::vector<Host>& values){
        if(cache.size()!=values.size() || (!values.empty() &&
            std::memcmp(cache.data(),values.data(),values.size()*sizeof(Host))!=0)){
            target.upload(values,transfers);cache=values;
        }
    }
    std::vector<int> cachedConductivityCoupled,cachedConductivityAdjacentCells,cachedGradientNeighbour;
    std::vector<double> cachedConductivityJump,cachedGradientWeights;
    std::vector<ThermalVector> cachedFaceArea,cachedCorrectionDirection,cachedNeighbourTransform;
    Array<int> offsets,faces,signs,deviceOwner,deviceNeighbour,coupled,fluxAdjacentCells;
    Array<GpuReal> fluxJump;
    Array<boundary::Face> jumpScheduleFaces;Array<boundary::Function> jumpScheduleFunctions;
    Array<boundary::Term> jumpScheduleTerms;Array<int> jumpScheduleSigns;Array<double> jumpScheduleTime;
    int jumpScheduleCount=0;
    Array<GpuReal> solution,anchorSolution,previousSolution,residual,neighbourTemperature,faceFlux;
    Array<GpuReal> windowSolution,windowBoundary,temperatureRemainder,windowRemainder;
    bool asymmetric=false,assemblyTopologyReady=false,residentBoundary=false,residentConductivity=false;
    Array<GpuReal> conductivityWeights,conductivityBoundary,conductivityNeighbour;
    Array<int> conductivityCoupled,conductivityAdjacentCells;
    Array<GpuReal> conductivityJump;
    Array<GpuReal> gradientWeights,valueInternal,valueBoundary,normalInternal,normalBoundary,jump,faceTemperature,boundaryValueDelta;
    Array<GpuReal> prescribedEnergy,appliedConductivity;Array<int> prescribedSelected,interfaceBoundaryFaces;
    ThermalInterfaceEnergyDeviceView interfaceEnergy[2];int interfaceEnergyOffset[2]={0,0};std::vector<int> cachedInterfaceBoundaryFaces;
    std::vector<double> cachedPrescribedEnergy;std::vector<int> cachedPrescribedSelected;
    const GpuReal* prescribedConductivity=nullptr;double prescribedInterval=0;
    Array<int> gradientNeighbour;
    Array<ThermalVector> faceArea,correctionDirection,neighbourTransform,gradient;

    cudaEvent_t inputReady=nullptr;
    void waitFor(void* producer){
        if(!inputReady)checked(cudaEventCreateWithFlags(&inputReady,cudaEventDisableTiming));
        checked(cudaEventRecord(inputReady,static_cast<cudaStream_t>(producer)));
        checked(cudaStreamWaitEvent(stream,inputReady,0));
    }
    Array<GpuReal> volume,gamma,area,delta,gradientInternal,gradientBoundary,correction;
    Array<GpuReal> capacity,rhs,diagonal,source,upper,lower,boundaryDiagonal,boundarySource,flux,operatorInterval;
    struct PreparedAssembly {
        int faces=0;
        bool valid=false,corrected=false,harmonic=false,transient=false,sourceFromCapacity=false;
        const GpuReal *conductivity=nullptr,*boundaryConductivity=nullptr,*temperature=nullptr,*capacity=nullptr,*rhs=nullptr;
        double interval=0;
    } prepared;
    SparsePhysicalDiffusionValues physicalValues()const{
        if(!prepared.valid)return {};
        return {internal,offsets.ptr,faces.ptr,gamma.ptr,area.ptr,delta.ptr,volume.ptr,prepared.capacity,
            operatorInterval.ptr,gradientInternal.ptr,gradientBoundary.ptr,prepared.transient,true};
    }
    void enqueueFlux(cudaStream_t target,bool boundaryOnly,const GpuReal* temperature,GpuReal origin,
        const GpuReal* anchors=nullptr){
        const int nf=owner.size(),start=boundaryOnly?internal:0,count=nf-start;
        const int threads=workPlan().thermalBlockThreads;
        if(count)matrixFaceFlux<<<(count+threads-1)/threads,threads,0,target>>>(nf,internal,start,deviceOwner.ptr,deviceNeighbour.ptr,
            upper.ptr,asymmetric?lower.ptr:upper.ptr,boundaryDiagonal.ptr,boundarySource.ptr,flux.ptr,
            temperature,neighbourTemperature.ptr,coupled.ptr,fluxAdjacentCells.ptr,fluxJump.ptr,faceFlux.ptr,physicalValues(),origin,anchors);
    }
    void assemblePrepared(cudaStream_t target,const double* deviceInterval=nullptr,const GpuReal* offsetsField=nullptr,GpuReal origin=0,const GpuReal* anchors=nullptr){
        const int n=cells,ni=internal,nf=prepared.faces,nb=nf-ni;
        setPhysicalDiffusionInterval<<<1,1,0,target>>>(prepared.interval,deviceInterval,operatorInterval.ptr);
        if(prepared.conductivity&&nf)diffusionDetail::interpolateResidentConductivity<<<(nf+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(nf,ni,deviceOwner.ptr,deviceNeighbour.ptr,
            prepared.conductivity,conductivityWeights.ptr,conductivityBoundary.ptr,conductivityNeighbour.ptr,conductivityCoupled.ptr,conductivityAdjacentCells.ptr,conductivityJump.ptr,prepared.boundaryConductivity,prepared.harmonic,gamma.ptr);
        if(prepared.temperature){
            if(nb&&prescribedConductivity)prescribeEnergyGradient<<<(nb+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(nb,prescribedSelected.ptr,prescribedEnergy.ptr,
                area.ptr+ni,prescribedConductivity,prescribedInterval,gradientBoundary.ptr,valueBoundary.ptr,normalBoundary.ptr,boundaryValueDelta.ptr,deviceInterval,appliedConductivity.ptr);
            if(nf)residentTemperatureFaces<<<(nf+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(nf,ni,deviceOwner.ptr,deviceNeighbour.ptr,
                offsetsField?offsetsField:prepared.temperature,gradientWeights.ptr,gradientNeighbour.ptr,valueInternal.ptr,valueBoundary.ptr,jump.ptr,faceTemperature.ptr,origin,anchors);
            if(prepared.corrected&&n)thermalGradientDetail::cellGradient<<<(n+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(n,offsets.ptr,faces.ptr,signs.ptr,
                faceTemperature.ptr,faceArea.ptr,volume.ptr,gradient.ptr,anchors,offsetsField,deviceOwner.ptr);
            if(prepared.corrected&&nf)residentNormalCorrection<<<(nf+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(nf,ni,deviceOwner.ptr,deviceNeighbour.ptr,
                offsetsField?offsetsField:prepared.temperature,gradient.ptr,gradientWeights.ptr,faceArea.ptr,area.ptr,correctionDirection.ptr,
                gradientNeighbour.ptr,normalInternal.ptr,normalBoundary.ptr,neighbourTransform.ptr,correction.ptr,origin,anchors);
        }else if(nb&&prescribedConductivity)prescribeEnergyGradient<<<(nb+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(nb,prescribedSelected.ptr,prescribedEnergy.ptr,
            area.ptr+ni,prescribedConductivity,prescribedInterval,gradientBoundary.ptr,nullptr,nullptr,nullptr,deviceInterval,appliedConductivity.ptr);
        if(nf)faceFactors<<<(nf+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(nf,ni,gamma.ptr,area.ptr,delta.ptr,gradientInternal.ptr,gradientBoundary.ptr,correction.ptr,prepared.corrected,nullptr,boundaryDiagonal.ptr,boundarySource.ptr,flux.ptr);
        if(n&&!anchors)cellAssembly<<<(n+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(n,ni,offsets.ptr,faces.ptr,signs.ptr,nullptr,flux.ptr,volume.ptr,prepared.corrected,nullptr,source.ptr);
        if(prepared.transient){
            if(n&&!anchors)transientCells<<<(n+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(n,volume.ptr,prepared.capacity,prepared.rhs,
                prepared.interval,prepared.sourceFromCapacity,nullptr,source.ptr,deviceInterval);
            if(nb){negate<<<(nb+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(nb,boundaryDiagonal.ptr,true);
                negate<<<(nb+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(nb,boundarySource.ptr,true);}
            if(nf)negate<<<(nf+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,target>>>(nf,flux.ptr,false);
        }
    }
    void setHostRemainder(const double* input,int count){
        temperatureRemainder.reserve(count);
        std::vector<GpuReal> tail(count);
        for(int i=0;i<count;++i)tail[i]=GpuReal(input[i]-double(GpuReal(input[i])));
        if(count)transfers.upload(temperatureRemainder.ptr,tail.data(),count*sizeof(GpuReal));
    }
    Implementation(){checked(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));transfers.bind(stream);}
    ~Implementation(){transfers.discard();if(stream){cudaStreamSynchronize(stream);cudaStreamDestroy(stream);}if(inputReady)cudaEventDestroy(inputReady);}
};
ImplicitDiffusion::ImplicitDiffusion():data_(new Implementation){}
ImplicitDiffusion::~ImplicitDiffusion()=default;
ExecutionGraphSignature ImplicitDiffusion::residentExecutionSignature()const{
    const auto& d=*data_;ExecutionGraphSignature key;key.add(this);key.add(workPlan().thermalBlockThreads);
    for(const void* p:{
        static_cast<const void*>(d.offsets.ptr),static_cast<const void*>(d.faces.ptr),static_cast<const void*>(d.signs.ptr),
        static_cast<const void*>(d.deviceOwner.ptr),static_cast<const void*>(d.deviceNeighbour.ptr),static_cast<const void*>(d.coupled.ptr),
        static_cast<const void*>(d.fluxAdjacentCells.ptr),static_cast<const void*>(d.fluxJump.ptr),static_cast<const void*>(d.solution.ptr),
        static_cast<const void*>(d.previousSolution.ptr),static_cast<const void*>(d.residual.ptr),static_cast<const void*>(d.neighbourTemperature.ptr),
        static_cast<const void*>(d.faceFlux.ptr),static_cast<const void*>(d.conductivityWeights.ptr),static_cast<const void*>(d.conductivityBoundary.ptr),
        static_cast<const void*>(d.conductivityNeighbour.ptr),static_cast<const void*>(d.conductivityCoupled.ptr),static_cast<const void*>(d.conductivityAdjacentCells.ptr),
        static_cast<const void*>(d.conductivityJump.ptr),static_cast<const void*>(d.gradientWeights.ptr),static_cast<const void*>(d.valueInternal.ptr),
        static_cast<const void*>(d.valueBoundary.ptr),static_cast<const void*>(d.normalInternal.ptr),static_cast<const void*>(d.normalBoundary.ptr),
        static_cast<const void*>(d.jump.ptr),static_cast<const void*>(d.faceTemperature.ptr),static_cast<const void*>(d.boundaryValueDelta.ptr),
        static_cast<const void*>(d.prescribedEnergy.ptr),static_cast<const void*>(d.appliedConductivity.ptr),static_cast<const void*>(d.prescribedSelected.ptr),static_cast<const void*>(d.gradientNeighbour.ptr),
        static_cast<const void*>(d.faceArea.ptr),static_cast<const void*>(d.correctionDirection.ptr),static_cast<const void*>(d.neighbourTransform.ptr),
        static_cast<const void*>(d.gradient.ptr),static_cast<const void*>(d.volume.ptr),static_cast<const void*>(d.gamma.ptr),
        static_cast<const void*>(d.area.ptr),static_cast<const void*>(d.delta.ptr),static_cast<const void*>(d.gradientInternal.ptr),
        static_cast<const void*>(d.gradientBoundary.ptr),static_cast<const void*>(d.correction.ptr),static_cast<const void*>(d.capacity.ptr),
        static_cast<const void*>(d.rhs.ptr),static_cast<const void*>(d.diagonal.ptr),static_cast<const void*>(d.source.ptr),
        static_cast<const void*>(d.operatorInterval.ptr),static_cast<const void*>(d.upper.ptr),static_cast<const void*>(d.lower.ptr),static_cast<const void*>(d.boundaryDiagonal.ptr),
        static_cast<const void*>(d.boundarySource.ptr),static_cast<const void*>(d.flux.ptr)
    })key.add(p);
    key.add(d.cells);key.add(d.internal);key.add(d.owner.size());
    key.add(d.asymmetric);key.add(d.residentBoundary);key.add(d.residentConductivity);
    key.add(d.prescribedConductivity);key.add(d.prescribedInterval);
    key.add(d.prepared.faces);key.add(d.prepared.valid);key.add(d.prepared.corrected);
    key.add(d.prepared.harmonic);key.add(d.prepared.transient);key.add(d.prepared.sourceFromCapacity);
    key.add(d.prepared.conductivity);key.add(d.prepared.boundaryConductivity);key.add(d.prepared.temperature);
    key.add(d.prepared.capacity);key.add(d.prepared.rhs);key.add(d.prepared.interval);
    return key;
}
void ImplicitDiffusion::assembleResident(const DiffusionInput& input,const DiffusionTransientInput* transient){
    auto& d=*data_;const int n=input.cells,ni=input.internalFaces,nf=input.owner.size(),nb=nf-ni;
    d.asymmetric=false;d.residentBoundary=input.deviceTemperature;d.residentConductivity=input.deviceConductivity;
    if(!d.assemblyTopologyReady||d.cells!=n||d.internal!=ni||d.owner!=input.owner||d.neighbour!=input.neighbour){
        std::vector<std::vector<std::pair<int,int>>> rows(n);
        for(int f=0;f<nf;++f){rows[input.owner[f]].push_back({f,1});if(f<ni)rows[input.neighbour[f]].push_back({f,-1});}
        std::vector<int> offsets(1,0),faces,signs;
        for(const auto& row:rows){for(auto entry:row){faces.push_back(entry.first);signs.push_back(entry.second);}offsets.push_back(faces.size());}
        d.offsets.upload(offsets,d.transfers);d.faces.upload(faces,d.transfers);d.signs.upload(signs,d.transfers);
        d.deviceOwner.upload(input.owner,d.transfers);d.deviceNeighbour.upload(input.neighbour,d.transfers);
        d.transfers.finish();d.cells=n;d.internal=ni;d.owner=input.owner;d.neighbour=input.neighbour;d.assemblyTopologyReady=true;
    }
    d.geometry(d.volume,d.cachedVolume,input.volume);d.geometry(d.area,d.cachedArea,input.area);d.geometry(d.delta,d.cachedDelta,input.delta);
    if(input.deviceConductivity){
        d.waitFor(input.conductivityStream);d.gamma.reserve(nf);
        d.geometry(d.conductivityWeights,d.cachedWeights,input.conductivityWeights);
        d.conductivityBoundary.upload(input.conductivityBoundary,d.transfers);
        d.conductivityNeighbour.upload(input.conductivityNeighbour,d.transfers);
        d.immutableInput(d.conductivityCoupled,d.cachedConductivityCoupled,input.conductivityCoupled);
        d.immutableInput(d.conductivityAdjacentCells,d.cachedConductivityAdjacentCells,input.conductivityAdjacentCells);d.immutableInput(d.conductivityJump,d.cachedConductivityJump,input.conductivityJump);
    }else d.gamma.upload(input.gamma,d.transfers);
    d.gradientInternal.upload(input.gradientInternal,d.transfers);d.gradientBoundary.upload(input.gradientBoundary,d.transfers);
    if(input.deviceTemperature){
        d.immutableInput(d.gradientWeights,d.cachedGradientWeights,input.gradientWeights);d.valueInternal.upload(input.valueInternal,d.transfers);
        d.valueBoundary.upload(input.valueBoundary,d.transfers);d.normalInternal.upload(input.normalInternal,d.transfers);
        d.normalBoundary.upload(input.normalBoundary,d.transfers);d.jump.upload(input.jump,d.transfers);
        d.boundaryValueDelta.upload(input.boundaryValueDelta,d.transfers);
        d.immutableInput(d.gradientNeighbour,d.cachedGradientNeighbour,input.gradientNeighbour);d.immutableInput(d.faceArea,d.cachedFaceArea,input.faceArea);
        d.immutableInput(d.correctionDirection,d.cachedCorrectionDirection,input.correctionDirection);d.immutableInput(d.neighbourTransform,d.cachedNeighbourTransform,input.neighbourTransform);
        d.gradient.reserve(n);d.faceTemperature.reserve(nf);d.correction.reserve(nf);
    }else d.correction.upload(input.correction,d.transfers);
    d.operatorInterval.reserve(1);d.source.reserve(n);d.boundaryDiagonal.reserve(nb);d.boundarySource.reserve(nb);d.flux.reserve(nf);
    if(transient){
        if(transient->deviceCapacity||transient->deviceRhs)d.waitFor(transient->readyStream);
        if(!transient->deviceCapacity)d.capacity.upload(*transient->capacity,d.transfers);
        if(!transient->deviceRhs)d.geometry(d.rhs,d.cachedRhs,*transient->rhs);
    }
    d.solution.reserve(n);d.residual.reserve(n);d.previousSolution.reserve(n);
    d.prepared={nf,true,input.corrected,input.harmonicConductivity,transient!=nullptr,
        transient?transient->sourceFromCapacity:false,input.deviceConductivity,input.deviceBoundaryConductivity,input.deviceTemperature,
        transient?(transient->deviceCapacity?transient->deviceCapacity:d.capacity.ptr):nullptr,
        transient?(transient->deviceRhs?transient->deviceRhs:d.rhs.ptr):nullptr,transient?transient->dt:0};
    d.assemblePrepared(d.stream);
}
void ImplicitDiffusion::enqueueResidentAssembly(void* executionStream,const double* deviceInterval){
    enqueueResidentAssembly(executionStream,deviceInterval,nullptr,0);
}
void ImplicitDiffusion::enqueueResidentAssembly(void* executionStream,const double* deviceInterval,const GpuReal* offsets,GpuReal origin){
    auto& d=*data_;
    if(!d.prepared.valid)throw std::logic_error("resident diffusion must be configured before enqueue");
    d.assemblePrepared(static_cast<cudaStream_t>(executionStream),deviceInterval,offsets,origin);
}
#include "SolidEnergyIncrement.cuh"
void ImplicitDiffusion::assemble(const DiffusionInput& input,DiffusionMatrix& output,const DiffusionTransientInput* transient){
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfers);
    assembleResident(input,transient);
    const int n=input.cells,ni=input.internalFaces,nf=input.owner.size(),nb=nf-ni;
    d.diagonal.reserve(n);d.upper.reserve(ni);
    const int work=std::max(n,ni),B=workPlan().thermalBlockThreads;
    if(work)materializePhysicalDiffusion<<<(work+B-1)/B,B,0,d.stream>>>(n,d.physicalValues(),d.diagonal.ptr,d.upper.ptr);
    d.diagonal.download(output.diagonal,n,d.transfers);d.source.download(output.source,n,d.transfers);d.upper.download(output.upper,ni,d.transfers);
    d.boundaryDiagonal.download(output.boundaryDiagonal,nb,d.transfers);d.boundarySource.download(output.boundarySource,nb,d.transfers);d.flux.download(output.fluxCorrection,nf,d.transfers);
    d.transfers.finish();
}
SparseDeviceLduValues ImplicitDiffusion::deviceValues()const{
    const auto& d=*data_;return {d.prepared.valid?nullptr:d.diagonal.ptr,d.prepared.valid?nullptr:d.upper.ptr,
        d.prepared.valid?nullptr:(d.asymmetric?d.lower.ptr:d.upper.ptr),d.source.ptr,d.boundaryDiagonal.ptr,d.boundarySource.ptr,
        d.stream,d.residentBoundary?d.jump.ptr:nullptr,d.physicalValues()};
}
GpuReal* ImplicitDiffusion::deviceSolution(){data_->hostSolutionCurrent=false;return data_->solution.ptr;}
const GpuReal* ImplicitDiffusion::deviceTemperature()const{return data_->solution.ptr;}
GpuReal* ImplicitDiffusion::deviceResidual(){return data_->residual.ptr;}
const GpuReal* ImplicitDiffusion::devicePreviousSolution()const{return data_->previousSolution.ptr;}
void ImplicitDiffusion::snapshotSolution(){
    auto& d=*data_;d.previousSolution.reserve(d.cells);enqueueResidentSnapshot(d.stream);
}
void ImplicitDiffusion::enqueueResidentSnapshot(void* stream){
    auto& d=*data_;if(d.cells)checked(cudaMemcpyAsync(d.previousSolution.ptr,d.solution.ptr,d.cells*sizeof(GpuReal),cudaMemcpyDeviceToDevice,static_cast<cudaStream_t>(stream)));
}
void ImplicitDiffusion::prepareResidentWindowSnapshot(){
    auto& d=*data_;d.windowSolution.reserve(d.cells);d.windowRemainder.reserve(d.cells);d.windowBoundary.reserve(d.owner.size()-d.internal);
}
void ImplicitDiffusion::enqueueResidentWindowSnapshot(void* executionStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(executionStream);const int nb=d.owner.size()-d.internal;
    if(d.cells)checked(cudaMemcpyAsync(d.windowSolution.ptr,d.solution.ptr,d.cells*sizeof(GpuReal),cudaMemcpyDeviceToDevice,stream));
    if(d.cells)checked(cudaMemcpyAsync(d.windowRemainder.ptr,d.temperatureRemainder.ptr,d.cells*sizeof(GpuReal),cudaMemcpyDeviceToDevice,stream));
    if(nb)checked(cudaMemcpyAsync(d.windowBoundary.ptr,d.faceTemperature.ptr+d.internal,nb*sizeof(GpuReal),cudaMemcpyDeviceToDevice,stream));
}
void ImplicitDiffusion::enqueueResidentWindowRestore(void* executionStream){
    auto& d=*data_;const auto stream=static_cast<cudaStream_t>(executionStream);const int nb=d.owner.size()-d.internal;
    if(d.cells)checked(cudaMemcpyAsync(d.solution.ptr,d.windowSolution.ptr,d.cells*sizeof(GpuReal),cudaMemcpyDeviceToDevice,stream));
    if(d.cells)checked(cudaMemcpyAsync(d.temperatureRemainder.ptr,d.windowRemainder.ptr,d.cells*sizeof(GpuReal),cudaMemcpyDeviceToDevice,stream));
    if(nb)checked(cudaMemcpyAsync(d.faceTemperature.ptr+d.internal,d.windowBoundary.ptr,nb*sizeof(GpuReal),cudaMemcpyDeviceToDevice,stream));
}
namespace {
__global__ void advanceBoundaryScheduleTime(double* time,const double* interval){if(!threadIdx.x)*time+=*interval;}
__global__ void evaluateBoundaryJumpSchedule(boundary::View program,const int* signs,const double* time,GpuReal* jump,GpuReal* fluxJump){
    const int face=blockIdx.x*blockDim.x+threadIdx.x;if(face>=program.count)return;
    const int function=program.faces[face].function[boundary::Temperature];if(function<0)return;
    const GpuReal value=signs[face]*boundary::evaluate(program,function,*time,0);
    jump[face]=value;if(fluxJump)fluxJump[face]=value;
}
}
void ImplicitDiffusion::configureBoundaryJumpSchedule(const boundary::Definition& definition,const std::vector<int>& signs,double initialTime){
    auto& d=*data_;boundary::validate(definition);
    if(definition.faces.size()!=signs.size()||definition.faces.size()!=std::size_t(d.owner.size()-d.internal))
        throw std::runtime_error("solid jump schedule extent mismatch");
    d.jumpScheduleCount=definition.faces.size();
    d.jumpScheduleFaces.upload(definition.faces,d.transfers);d.jumpScheduleFunctions.upload(definition.functions,d.transfers);
    d.jumpScheduleTerms.upload(definition.terms,d.transfers);d.jumpScheduleSigns.upload(signs,d.transfers);
    d.jumpScheduleTime.upload(std::vector<double>{initialTime},d.transfers);d.transfers.finish();
}
void ImplicitDiffusion::enqueueBoundaryJumpSchedule(void* stream,const double* interval){
    auto& d=*data_;if(!d.jumpScheduleCount)return;
    const auto execution=static_cast<cudaStream_t>(stream);
    advanceBoundaryScheduleTime<<<1,1,0,execution>>>(d.jumpScheduleTime.ptr,interval);
    const boundary::View view{d.jumpScheduleFaces.ptr,d.jumpScheduleFunctions.ptr,d.jumpScheduleTerms.ptr,d.jumpScheduleCount};
    evaluateBoundaryJumpSchedule<<<(d.jumpScheduleCount+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,execution>>>(view,d.jumpScheduleSigns.ptr,d.jumpScheduleTime.ptr,d.jump.ptr,d.fluxJump.ptr);
}
void ImplicitDiffusion::enqueueResidentInterfaceEnergy(void* stream){
    auto& d=*data_;
    for(int segment=0;segment<2;++segment){const auto& view=d.interfaceEnergy[segment];if(view.enabled&&view.faces)
        scatterInterfaceEnergy<<<(view.faces+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,static_cast<cudaStream_t>(stream)>>>(view.faces,
            d.interfaceBoundaryFaces.ptr+d.interfaceEnergyOffset[segment],view.energy,d.prescribedEnergy.ptr);}
}
void ImplicitDiffusion::prescribeBoundaryEnergy(const std::vector<double>& energy,const std::vector<int>& selected,
    double interval,const GpuReal* conductivity,void* propertyStream){
    auto& d=*data_;std::vector<double> hostEnergy(energy);


    for(int segment=0;segment<2;++segment){const auto& view=d.interfaceEnergy[segment];if(view.enabled)for(int i=0;i<view.faces;++i)
        hostEnergy[d.cachedInterfaceBoundaryFaces[d.interfaceEnergyOffset[segment]+i]]=0;}
    d.geometry(d.prescribedEnergy,d.cachedPrescribedEnergy,hostEnergy);
    if(d.cachedPrescribedSelected!=selected){d.prescribedSelected.upload(selected,d.transfers);d.cachedPrescribedSelected=selected;}
    for(int segment=0;segment<2;++segment){const auto& view=d.interfaceEnergy[segment];if(view.enabled&&view.faces){
        d.waitFor(view.producerStream);
        scatterInterfaceEnergy<<<(view.faces+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,d.stream>>>(view.faces,
            d.interfaceBoundaryFaces.ptr+d.interfaceEnergyOffset[segment],view.energy,d.prescribedEnergy.ptr);
    }}
    d.appliedConductivity.reserve(selected.size());
    d.prescribedConductivity=conductivity;d.prescribedInterval=interval;if(conductivity)d.waitFor(propertyStream);
}
void ImplicitDiffusion::setInterfaceEnergy(const std::vector<int>& boundaryFaces,const ThermalInterfaceEnergyDeviceView& view,
    const ThermalInterfaceEnergyDeviceView& appended){
    auto& d=*data_;const ThermalInterfaceEnergyDeviceView next[2]={view,appended};
    const int offsets[2]={0,static_cast<int>(boundaryFaces.size())-appended.faces};
    bool changed=d.cachedInterfaceBoundaryFaces!=boundaryFaces;
    for(int i=0;i<2;++i)changed=changed||d.interfaceEnergy[i].enabled!=next[i].enabled
        ||d.interfaceEnergy[i].faces!=next[i].faces||d.interfaceEnergyOffset[i]!=offsets[i];
    if(changed)d.cachedPrescribedEnergy.clear();
    d.interfaceEnergy[0]=view;d.interfaceEnergy[1]=appended;d.interfaceEnergyOffset[0]=offsets[0];d.interfaceEnergyOffset[1]=offsets[1];
    for(const auto& input:d.interfaceEnergy)if(input.enabled&&(input.faces<0||input.faces>static_cast<int>(boundaryFaces.size())))
        throw std::runtime_error("solid interface device energy map is incomplete");
    if(view.enabled&&appended.enabled&&view.faces+appended.faces>static_cast<int>(boundaryFaces.size()))
        throw std::runtime_error("solid interface device energy segments overlap");
    if((view.enabled||appended.enabled)&&d.cachedInterfaceBoundaryFaces!=boundaryFaces){d.interfaceBoundaryFaces.upload(boundaryFaces,d.transfers);d.cachedInterfaceBoundaryFaces=boundaryFaces;}
}
void ImplicitDiffusion::refreshBoundaryTemperature(){enqueueResidentBoundaryTemperature(data_->stream);}
void ImplicitDiffusion::enqueueResidentBoundaryTemperature(void* stream){
    auto& d=*data_;if(!d.residentBoundary)return;const int nf=d.owner.size();
    if(nf)residentTemperatureFaces<<<(nf+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,static_cast<cudaStream_t>(stream)>>>(nf,d.internal,d.deviceOwner.ptr,d.deviceNeighbour.ptr,
        d.solution.ptr,d.gradientWeights.ptr,d.gradientNeighbour.ptr,d.valueInternal.ptr,d.valueBoundary.ptr,d.jump.ptr,d.faceTemperature.ptr);
}
void ImplicitDiffusion::initializeBoundaryTemperature(const std::vector<double>& temperature){
    auto& d=*data_;const int nb=d.owner.size()-d.internal;
    if(!d.residentBoundary||temperature.size()!=static_cast<std::size_t>(nb))throw std::invalid_argument("initial resident boundary temperature extent mismatch");
    if(nb)d.transfers.uploadConverted(d.faceTemperature.ptr+d.internal,temperature.data(),nb);
}
const GpuReal* ImplicitDiffusion::deviceBoundaryTemperature()const{
    const auto& d=*data_;return d.residentBoundary&&d.faceTemperature.ptr?d.faceTemperature.ptr+d.internal:nullptr;
}
bool ImplicitDiffusion::residentIteration()const{return data_->residentBoundary&&data_->residentConductivity;}
void ImplicitDiffusion::uploadSolution(const double* input,int count){
    auto& d=*data_;const bool current=d.hostSolutionCurrent&&d.hostSolution.size()==static_cast<std::size_t>(count)
        &&std::equal(d.hostSolution.begin(),d.hostSolution.end(),input);
    d.solution.reserve(count);d.residual.reserve(count);d.anchorSolution.reserve(count);
    if(!current){
        if(d.temperatureRemainder.ptr)d.setHostRemainder(input,count);
        if(d.hostAnchor.size()==static_cast<std::size_t>(count)&&std::equal(d.hostAnchor.begin(),d.hostAnchor.end(),input)){
            if(count)checked(cudaMemcpyAsync(d.solution.ptr,d.anchorSolution.ptr,count*sizeof(GpuReal),cudaMemcpyDeviceToDevice,d.stream));
        }else d.transfers.uploadConverted(d.solution.ptr,input,count);
    }
    if(count){d.hostAnchor.assign(input,input+count);checked(cudaMemcpyAsync(d.anchorSolution.ptr,d.solution.ptr,count*sizeof(GpuReal),cudaMemcpyDeviceToDevice,d.stream));}
    else d.hostAnchor.clear();
    d.hostSolutionCurrent=current;
}
void ImplicitDiffusion::copySolution(const GpuReal* input,int count,void* stream){
    auto& d=*data_;d.hostSolutionCurrent=false;d.waitFor(stream);d.solution.reserve(count);d.residual.reserve(count);
    if(count&&d.temperatureRemainder.ptr){d.temperatureRemainder.reserve(count);checked(cudaMemsetAsync(d.temperatureRemainder.ptr,0,count*sizeof(GpuReal),d.stream));}
    if(count)checked(cudaMemcpyAsync(d.solution.ptr,input,count*sizeof(GpuReal),cudaMemcpyDeviceToDevice,d.stream));
}
void ImplicitDiffusion::downloadSolution(double* output,int count){
    auto& d=*data_;d.transfers.downloadConverted(output,d.solution.ptr,count);d.transfers.finish();
    if(count&&d.temperatureRemainder.ptr){
        std::vector<GpuReal> low(count);d.transfers.download(low.data(),d.temperatureRemainder.ptr,count*sizeof(GpuReal));d.transfers.finish();
        for(int i=0;i<count;++i)output[i]+=double(low[i]);
    }
    d.hostSolution.assign(output,output+count);d.hostSolutionCurrent=true;
}
void ImplicitDiffusion::downloadResidual(double* output,int count){
    auto& d=*data_;d.transfers.downloadConverted(output,d.residual.ptr,count);d.transfers.finish();
}
void ImplicitDiffusion::downloadBoundaryState(std::vector<double>& temperature,std::vector<double>& gradient){
    auto& d=*data_;if(!d.residentBoundary){temperature.clear();gradient.clear();return;}
    const int n=d.owner.size()-d.internal;temperature.resize(n);gradient.resize(n);
    if(n){d.transfers.downloadConverted(temperature.data(),d.faceTemperature.ptr+d.internal,n);
        d.transfers.downloadConverted(gradient.data(),d.normalBoundary.ptr,n);}d.transfers.finish();
}
const GpuReal* ImplicitDiffusion::deviceBoundaryFlux()const{return data_->faceFlux.ptr;}
const GpuReal* ImplicitDiffusion::deviceVolume()const{return data_->volume.ptr;}
const GpuReal* ImplicitDiffusion::deviceBoundaryArea()const{return data_->area.ptr?data_->area.ptr+data_->internal:nullptr;}
const GpuReal* ImplicitDiffusion::deviceBoundaryGradient()const{return data_->normalBoundary.ptr;}
const GpuReal* ImplicitDiffusion::deviceBoundaryEnergy()const{return data_->prescribedEnergy.ptr;}
void ImplicitDiffusion::downloadBoundaryCoefficients(std::vector<double>& diagonal,std::vector<double>& source){
    auto& d=*data_;const int nb=d.owner.size()-d.internal;
    d.boundaryDiagonal.download(diagonal,nb,d.transfers);d.boundarySource.download(source,nb,d.transfers);d.transfers.finish();
}
void ImplicitDiffusion::retain(const DiffusionInput& input,const DiffusionMatrix& matrix){
    auto& d=*data_;d.prepared.valid=false;d.assemblyTopologyReady=false;d.residentBoundary=false;d.residentConductivity=false;d.cells=input.cells;d.internal=input.internalFaces;d.owner=input.owner;d.neighbour=input.neighbour;
    d.deviceOwner.upload(input.owner,d.transfers);d.deviceNeighbour.upload(input.neighbour,d.transfers);
    d.diagonal.upload(matrix.diagonal,d.transfers);d.source.upload(matrix.source,d.transfers);
    d.upper.upload(matrix.upper,d.transfers);d.lower.upload(matrix.lower,d.transfers);d.asymmetric=!matrix.lower.empty();
    d.boundaryDiagonal.upload(matrix.boundaryDiagonal,d.transfers);d.boundarySource.upload(matrix.boundarySource,d.transfers);
    d.flux.upload(matrix.fluxCorrection,d.transfers);
    if(matrix.fluxCorrection.empty()){d.flux.reserve(input.owner.size());checked(cudaMemsetAsync(d.flux.ptr,0,input.owner.size()*sizeof(GpuReal),d.stream));}
    d.solution.reserve(input.cells);d.residual.reserve(input.cells);
}
void ImplicitDiffusion::flux(const std::vector<double>& neighbour,const std::vector<int>& coupled,
    const std::vector<int>& adjacentCells,const std::vector<double>& jump,std::vector<double>& output,bool boundaryOnly,bool download){
    auto& d=*data_;const int nf=d.owner.size(),start=boundaryOnly?d.internal:0,count=nf-start;
    d.neighbourTemperature.upload(neighbour,d.transfers);d.coupled.upload(coupled,d.transfers);d.faceFlux.reserve(count);
    d.fluxAdjacentCells.upload(adjacentCells,d.transfers);d.fluxJump.upload(jump,d.transfers);
    if(count)matrixFaceFlux<<<(count+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,d.stream>>>(nf,d.internal,start,d.deviceOwner.ptr,d.deviceNeighbour.ptr,
        d.upper.ptr,d.asymmetric?d.lower.ptr:d.upper.ptr,d.boundaryDiagonal.ptr,d.boundarySource.ptr,d.flux.ptr,
        d.solution.ptr,d.neighbourTemperature.ptr,d.coupled.ptr,d.fluxAdjacentCells.ptr,d.fluxJump.ptr,d.faceFlux.ptr,d.physicalValues());
    if(download){d.faceFlux.download(output,count,d.transfers);d.transfers.finish();}
}

void ImplicitDiffusion::enqueueResidentBoundaryFlux(void* stream){enqueueResidentFlux(stream,true);}
void ImplicitDiffusion::enqueueResidentFlux(void* stream,bool boundaryOnly){
    enqueueResidentFlux(stream,boundaryOnly,0);
}
void ImplicitDiffusion::enqueueResidentFlux(void* stream,bool boundaryOnly,GpuReal origin){
    auto& d=*data_;
    d.enqueueFlux(static_cast<cudaStream_t>(stream),boundaryOnly,d.solution.ptr,origin);
}

void ImplicitDiffusion::transient(const std::vector<double>& volume,const std::vector<double>& capacity,
    const std::vector<double>& rhs,double dt,bool sourceFromCapacity,DiffusionMatrix& matrix){
    auto& d=*data_;PinnedTransferQueue::Operation operation(d.transfers);const int n=volume.size(),ni=matrix.upper.size(),nl=matrix.lower.size(),nb=matrix.boundaryDiagonal.size(),nf=matrix.fluxCorrection.size();
    d.prepared.valid=false;d.cachedVolume.clear();d.cachedRhs.clear();
    d.volume.upload(volume,d.transfers);d.capacity.upload(capacity,d.transfers);d.rhs.upload(rhs,d.transfers);
    d.diagonal.upload(matrix.diagonal,d.transfers);d.source.upload(matrix.source,d.transfers);d.upper.upload(matrix.upper,d.transfers);d.lower.upload(matrix.lower,d.transfers);
    d.boundaryDiagonal.upload(matrix.boundaryDiagonal,d.transfers);d.boundarySource.upload(matrix.boundarySource,d.transfers);d.flux.upload(matrix.fluxCorrection,d.transfers);
    if(n)transientCells<<<(n+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,d.stream>>>(n,d.volume.ptr,d.capacity.ptr,d.rhs.ptr,dt,sourceFromCapacity,d.diagonal.ptr,d.source.ptr);
    if(ni)negate<<<(ni+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,d.stream>>>(ni,d.upper.ptr,false);
    if(nl)negate<<<(nl+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,d.stream>>>(nl,d.lower.ptr,false);
    if(nb){negate<<<(nb+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,d.stream>>>(nb,d.boundaryDiagonal.ptr,true);negate<<<(nb+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,d.stream>>>(nb,d.boundarySource.ptr,true);}
    if(nf)negate<<<(nf+ugkp::gpu::workPlan().thermalBlockThreads-1)/ugkp::gpu::workPlan().thermalBlockThreads,ugkp::gpu::workPlan().thermalBlockThreads,0,d.stream>>>(nf,d.flux.ptr,false);
    d.diagonal.download(matrix.diagonal,n,d.transfers);d.source.download(matrix.source,n,d.transfers);d.upper.download(matrix.upper,ni,d.transfers);d.lower.download(matrix.lower,nl,d.transfers);
    d.boundaryDiagonal.download(matrix.boundaryDiagonal,nb,d.transfers);d.boundarySource.download(matrix.boundarySource,nb,d.transfers);d.flux.download(matrix.fluxCorrection,nf,d.transfers);
    d.transfers.finish();
}

}}
