#ifndef UGKP_GPU_INTERFACE_EXCHANGE_CUH
#define UGKP_GPU_INTERFACE_EXCHANGE_CUH
namespace ugkp { namespace interfaceExchange {


template<class Real>
__global__ void sumMappedFaceValues(int rows,const int* offsets,
    const int* sourceIndices,const Real* source,Real* destination,int count)
{
    const int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=rows)return;
    Real value=0,gradient=0;
    for(int entry=offsets[row];entry<offsets[row+1];++entry)
    {
        const int slot=sourceIndices[entry];
        value+=source[slot];
        gradient+=source[size_t(count)+slot];
    }
    destination[row]=value;
    destination[size_t(rows)+row]=gradient;
}
}}
#endif
