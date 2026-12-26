#pragma once
#include "../Diagnostics.H"
#include "WallModelTypes.H"
#include "WallGeometryTypes.H"
namespace ugkwp { namespace gaswall {



template<class R,int Ns>
__global__ void publishCellAverageWallGeometryKernel(int count,const WallMatchingGeometry* geometry,
    const WallMatchingStatus* status,WallInput<R,Ns>* input,const int* offsets,int* matchingCells,R* matchingWeights,
    ugkp::diagnostics::DeviceContext* diagnostics)
{
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(!ugkp::diagnostics::blockMayProceed(diagnostics))return;
    if(row>=count||status->invalidFace>=0||status->firstInvalidRow<count)return;
    const auto& g=geometry[row];WallInput<R,Ns> next{};
    next.matchingDistance=g.matchingDistance;next.ownerDistance=g.ownerDistance;
    for(int k=0;k<3;++k)next.normal[k]=g.normal[k];


    next.quadrature.volume=g.volume;next.quadrature.firstMoment=g.firstMoment;
    next.diagnostics=diagnostics;
    // Rows are allocated at configuration time. The donor and weight may
    // change on every geometric commit, including transitions into a gap.
    input[row]=next;
    const int j=offsets[row];
    matchingCells[j]=g.donor;
    matchingWeights[j]=R(g.donorWeight);
    if(offsets[row+1]==j+2){
        matchingCells[j+1]=g.ownerCell;
        matchingWeights[j+1]=R(1.0-g.donorWeight);
    }
}
}}
