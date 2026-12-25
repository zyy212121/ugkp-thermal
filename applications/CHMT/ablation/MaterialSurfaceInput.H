#pragma once
#include "ablation/InterfaceMath.H"
#include "coupling/IntervalContracts.H"
namespace chmt {



CHMT_HD inline void setMaterialSurfaceGasDrive(SurfacePhysicsInput& in,
    const GasPrimitive& bulk,const GasGradient* gradient,PhysicalReal phaseVolume,PhysicalReal donorShare,
    const WallFaceSample* accepted,const PhysicsConfig& physics){
    in.bulk=bulk;if(gradient)in.gradient=*gradient;
    in.gasInventory=conservativeGas(bulk,phaseVolume*donorShare,physics);
    if(accepted){
        in.useAcceptedFlux=true;
        for(int s=0;s<Ns;++s){in.acceptedGasSpecies[s]=accepted->speciesRate[s];
            in.acceptedPoreSpecies[s]=accepted->poreRate[s];in.acceptedPoreSweep[s]=accepted->poreSweepRate[s];}
        for(int c=0;c<Nc;++c)in.acceptedCondensed[c]=accepted->condensedRate[c];
    }
}
CHMT_HD inline void setMaterialSurfaceMatching(SurfacePhysicsInput& in,const GasWallClosureContext& context){
    in.wallContext=context;in.bulk.pressure=context.matchingPressure;
}
CHMT_HD inline void setMaterialSurfaceGasGeometry(SurfacePhysicsInput& in,Real area,Vec3 normal,
    Vec3 gasAreaVector,Real gasDistance,PhysicalVec3 baseVelocity,Real dt){
    const Real gasArea=mag(gasAreaVector);
    in.area=area;in.normal=normal;in.gasArea=gasArea;
    in.gasNormal=-gasAreaVector/gasArea;in.gasDistance=gasDistance;in.dt=dt;
    in.baseVelocity=baseVelocity;
}
CHMT_HD inline void setMaterialSurfaceSolidGeometry(SurfacePhysicsInput& in,Real distance,int cell,int face,
    const Vec3* areas,const int* offsets,const int* faces,const BoundaryKind* kinds,bool poreOutflow){
    const Real area=mag(areas[face]);
    in.solidDistance=distance;in.solidArea=area;in.solidNormal=areas[face]/area;
    in.poreBoundaryArea=in.solidArea;
    if(!poreOutflow||!in.ablating||in.useAcceptedFlux)return;
    for(int i=offsets[cell];i<offsets[cell+1];++i){
        const int other=faces[i];
        if(other!=face&&kinds[other]==BoundaryKind::Interface)in.poreBoundaryArea+=PhysicalReal(mag(areas[other]));
    }
}
}
