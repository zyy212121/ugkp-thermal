#pragma once
#include "core/Types.H"

namespace chmt {
// Resistances in series. Scale by the smaller permeability to avoid the
// product of two small physical coefficients in the single-precision path.
CHMT_HD inline PhysicalReal seriesPermeability(PhysicalReal a,PhysicalReal b,
    PhysicalReal da,PhysicalReal db){
    if(a==b)return a;
    if(!(a>0&&b>0))return 0;
    const PhysicalReal lo=minValue(a,b),ratio=lo/maxValue(a,b);
    const PhysicalReal distance=da+db;
    const PhysicalReal series=a<b?da+ratio*db:db+ratio*da;
    return distance>0?lo*(distance/series):lo*(PhysicalReal(2)/(PhysicalReal(1)+ratio));
}

template<class Mesh>
CHMT_HD inline PhysicalReal facePermeability(const Mesh& m,int f,int left,int right,
    PhysicalReal a,PhysicalReal b){
    if(a==b)return a;
    // The area cancels from the ratio of the two projected half-distances.
    const auto area=m.areaVectors[f];
    const int mate=m.boundaryKind[f]==BoundaryKind::Periodic?m.periodicPartner[f]:f;
    const auto dl=absValue(dot(m.faceCentres[f]-m.cellCentres[left],area));
    const auto dr=absValue(dot(m.cellCentres[right]-m.faceCentres[mate],area));
    return seriesPermeability(a,b,PhysicalReal(dl),PhysicalReal(dr));
}

struct MaterialFaceTransport {
    PhysicalReal sweptPore[Ns]{},darcyPore[Ns]{},diffusivePore[Ns]{};
    EnergyReal sweptTemperature=0,darcyTemperature=0;
    bool darcyFromLeft=true;
    // Reuse the exact face coefficient in the implicit correction.
    PhysicalReal permeability=0;
};
}
