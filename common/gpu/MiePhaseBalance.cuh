#ifndef UGKP_GPU_MIE_PHASE_BALANCE_CUH
#define UGKP_GPU_MIE_PHASE_BALANCE_CUH
#include "MieOpticalProperties.H"
#include <cuda_runtime.h>
#include <type_traits>
namespace ugkp { namespace gpu { namespace mieDetail {
__device__ inline MiePhaseScale phaseScale(RadiationReal value){return {value,0};}
__device__ inline MiePhaseScale phaseScale(MiePhaseScale value){return value;}
__device__ inline void storeScale(RadiationReal& target,MiePhaseScale value){target=value.high;}
__device__ inline void storeScale(MiePhaseScale& target,MiePhaseScale value){target=value;}

template<class Scale>
__device__ inline auto phaseProbability(MieOpticalTableView table,const MieBracket& diameter,
    const MieBracket& temperature,const RadiationReal* weights,const MieBracket* cosines,
    const Scale* scaling,int directions,int row,int column){
    const RadiationReal raw=miePhaseAt(table,diameter,temperature,cosines[row*directions+column])
        /radiationFourPi<RadiationReal>;
    if constexpr(std::is_same_v<Scale,RadiationReal>){
        // The public single-field interface reports the coefficients its caller can represent.
        return weights[column]*scaling[row]*raw*scaling[column];
    }else{
        return scaling[row].times(scaling[column]).times(raw).times(weights[column]);
    }
}

__device__ inline MiePhaseScale normalizedScale(MiePhaseScale scale,MiePhaseScale rowSum){
    if(!(rowSum.high>0)||!std::isfinite(rowSum.high))return scale;
    const RadiationReal root=std::sqrt(rowSum.high);
    // Recover the low part of sqrt(sum) when the rounded root already equals one.
    rowSum.addProduct(-root,root);
    const auto divisor=MiePhaseScale{root,0}.shifted((rowSum.high/root)*RadiationReal(0.5));
    return scale.dividedBy(divisor);
}

__device__ inline RadiationReal errorMagnitude(MiePhaseScale residual){
    return std::isfinite(residual.high)?std::fabs(residual.high):RadiationReal(INFINITY);
}
static __global__ void phaseBrackets(int count,MieOpticalTableView table,const RadiationReal* cosines,MieBracket* brackets){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)brackets[i]=mieLinearBracket(table.mu,table.angles,cosines[i]);
}
template<class Scale>
static __global__ void balancePhase(int count,int directions,MieOpticalTableView table,const MieOpticalQuery* queries,
    const RadiationReal* weights,const MieBracket* cosines,RadiationReal tolerance,int maximumIterations,
    Scale* scaling,Scale* nextScaling,RadiationReal* rowError,RadiationReal* columnError,MiePhaseMetrics* metrics,
    const RadiationReal* scattering=nullptr){
    const int cell=blockIdx.x;if(cell>=count)return;
    const std::size_t offset=std::size_t(cell)*directions;
    Scale* current=scaling+offset;Scale* next=nextScaling+offset;
    RadiationReal* rows=rowError+offset;RadiationReal* columns=columnError+offset;
    if(scattering&&scattering[cell]==0){
        for(int row=threadIdx.x;row<directions;row+=blockDim.x)storeScale(current[row],{1,0});
        if(!threadIdx.x)metrics[cell]={};return;
    }
    const auto diameter=mieLogBracket(table.diameter,table.diameters,queries[cell].diameter);
    const auto temperature=mieLinearBracket(table.temperature,table.temperatures,queries[cell].temperature);
    for(int row=threadIdx.x;row<directions;row+=blockDim.x)storeScale(current[row],{1,0});
    __shared__ bool finished;
    __syncthreads();
    const int limit=maximumIterations>1?maximumIterations:1;
    for(int iteration=1;iteration<=limit;++iteration){
        for(int row=threadIdx.x;row<directions;row+=blockDim.x){
            MiePhaseScale sum{};
            if(iteration==1 || !std::is_same_v<Scale,MiePhaseScale>){
                for(int column=0;column<directions;++column)
                    sum.add(phaseProbability(table,diameter,temperature,weights,cosines,current,directions,row,column));
            }else sum=phaseScale(next[row]);
            storeScale(next[row],normalizedScale(phaseScale(current[row]),sum));
        }
        __syncthreads();
        for(int row=threadIdx.x;row<directions;row+=blockDim.x)current[row]=next[row];
        __syncthreads();
        for(int row=threadIdx.x;row<directions;row+=blockDim.x){
            MiePhaseScale sum{},weightedColumn{};
            for(int column=0;column<directions;++column){
                sum.add(phaseProbability(table,diameter,temperature,weights,cosines,current,directions,row,column));
                weightedColumn.addProduct(weights[column],phaseProbability(table,diameter,temperature,weights,cosines,current,directions,column,row));
            }
            if constexpr(std::is_same_v<Scale,MiePhaseScale>)next[row]=sum;
            rows[row]=errorMagnitude(sum.shifted(-1));
            columns[row]=errorMagnitude(weightedColumn.shifted(-weights[row]).dividedBy({weights[row],0}));
        }
        __syncthreads();
        if(!threadIdx.x){
            MiePhaseMetrics result;

            for(int row=0;row<directions;++row){
                result.rowError=std::fmax(result.rowError,rows[row]);
                result.columnError=std::fmax(result.columnError,columns[row]);
                result.scalingCorrection=std::fmax(result.scalingCorrection,errorMagnitude(phaseScale(current[row]).shifted(-1)));
            }
            result.iterations=iteration;metrics[cell]=result;
            finished=result.rowError<=tolerance&&result.columnError<=tolerance;
        }
        __syncthreads();if(finished)break;
    }
}

}}}
#endif
