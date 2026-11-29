#pragma once
#include "ThermalFieldOperators.H"
#include "ThermalCoordinateMath.cuh"
namespace ugkp { namespace gpu { namespace thermalGradientDetail {
static __global__ void cellGradient(int n,const int* offsets,const int* faces,const int* signs,
    const GpuReal* value,const ThermalVector* area,const GpuReal* volume,ThermalVector* output,
    const GpuReal* anchors=nullptr,const GpuReal* change=nullptr,const int* owner=nullptr,const GpuReal* low=nullptr){
    const int c=blockIdx.x*blockDim.x+threadIdx.x;if(c>=n)return;ThermalVector g;
    for(int j=offsets[c];j<offsets[c+1];++j){const int f=faces[j];
        GpuReal face=value[f];
        if((anchors||low)&&signs[j]<0)
            face=thermalCoordinate::Field{change,low,anchors,0}.difference(owner[f],c).shifted(face).high;
        const ThermalVector v{area[f].x*face,area[f].y*face,area[f].z*face};
        if(signs[j]>0){g.x+=v.x;g.y+=v.y;g.z+=v.z;}else{g.x-=v.x;g.y-=v.y;g.z-=v.z;}}
    output[c]={g.x/volume[c],g.y/volume[c],g.z/volume[c]};
}
}}}
