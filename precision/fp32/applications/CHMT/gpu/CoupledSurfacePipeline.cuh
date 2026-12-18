#include "gasTransport/GasPoreGeometry.H"
#ifndef CHMT_COUPLED_SURFACE_PIPELINE_CUH
#define CHMT_COUPLED_SURFACE_PIPELINE_CUH
#include "gpu/GasWallMath.H"
#include "materials/GasShearErosion.H"
#include "../../../common/gasTransport/WallHeatExposure.H"
#include "gpu/GasWindowProgram.H"
#include "gpu/CoupledGasInterval.H"
#include "gpu/CoupledSurfaceHistory.H"
#include "gpu/ResidentMaterialDrive.H"
#include "coupling/IntervalContracts.H"
namespace chmt {


struct CoupledSurfaceInput {
    SurfacePacketIdentity identity{};
    bool ablating=false;
    PhysicalReal area=0,gasDistance=0;Real sweptVolume=0;
    PhysicalVec3 normal{},particleMaterialVelocity{};
};
__global__ void archiveMaterialDriveInterval(const CoupledGasInterval* current,ResidentMaterialDriveInterval* output){
    if(!threadIdx.x&&!blockIdx.x)*output={current->localBegin,current->localEnd,current->actualDt};
}
#include "gpu/CoupledSurfaceArchive.inc"
__global__ void publishParticleMaterialSurfaceKernel(int count,const int* faces,
    const CoupledSurfaceInput* geometry,const WallFaceSample* program,GasWallProgramPosition position,
    GpuReal* temperature,GpuReal* ux,GpuReal* uy,GpuReal* uz,GpuReal* effusivity,const CoupledGasInterval* interval=nullptr){
    const int slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=count)return;
    if(interval)position=interval->endpoint;
    const int f=faces[slot];const auto wall=sampleResidentGasWallFace(program,count,position,slot);
    temperature[f]=wall.temperature;effusivity[f]=wall.materialEffusivity;const auto velocity=geometry[slot].particleMaterialVelocity;
    ux[f]=velocity.x;uy[f]=velocity.y;uz[f]=velocity.z;
}




__global__ void boundSurfaceProgressKernel(const SharedGasDeviceView* state,
    const int* cells,int cellCount,const int* faceSlot,const CoupledSurfaceInput* geometry,const WallFaceSample* program,
    int count,GasWallProgramPosition position,Real dt,bool transportReady,PhysicalReal* progress,
    const CoupledGasInterval* interval=nullptr,int stage=0){
    if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
    position=coupledGasPosition(interval,stage,position);
    dt=ugkwp::gasResidentStepDt(*state,dt);
    const auto& v=*state;const int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(index>=cellCount)return;const int cell=cells[index];
    PhysicalReal demand[Ns]{},other[Ns]{},demandMass=0,otherMass=0;
    const PhysicalReal phase=ugkwp::gasCellAperture(v,cell);
    const PhysicalReal volume=v.gasGeometry.enabled?PhysicalReal(v.gasGeometry.oldVolume[cell]):v.V[cell];
    for(int j=0;j<v.cellPlaneCount[cell];++j){
        const int f=v.cellFaceId[v.cellPlaneStart[cell]+j];const int slot=faceSlot[f];
        if(slot>=0){
            const auto w=sampleResidentGasWallFace(program,count,position,slot);
            PhysicalReal primaryMass=0,darcyMass=0,sweepMass=0;
            for(int k=0;k<Ns;++k){
                primaryMass+=w.speciesRate[k];darcyMass+=w.poreRate[k]-w.poreSweepRate[k];sweepMass+=w.poreSweepRate[k];


                demand[k]+=geometry[slot].area*(maxValue(0,-w.speciesRate[k])
                    +maxValue(0,-(w.poreRate[k]-w.poreSweepRate[k])));
                other[k]+=geometry[slot].area*maxValue(0,-w.poreSweepRate[k]);
            }
            demandMass+=geometry[slot].area*(maxValue(0,-primaryMass)+maxValue(0,-darcyMass));
            otherMass+=geometry[slot].area*maxValue(0,-sweepMass);
        }else if(transportReady){
            const PhysicalReal sign=v.faceOwner[f]==cell?1:-1;
            const Real opening=ugkwp::gasFaceAperture(v,f);
            otherMass+=opening*maxValue(0,sign*v.gasPhiRho[f]);
            for(int k=0;k<Ns;++k)other[k]+=opening*maxValue(0,sign*v.gasSpecies.flux[k*v.nFaces+f]);
        }
    }
    PhysicalReal factor=1;
    for(int k=0;k<Ns;++k)if(demand[k]>0&&dt>0){
        const PhysicalReal inventory=phase*v.gasSpecies.rho[k*v.nCells+cell]*volume;

        const PhysicalReal available=maxValue(0,inventory-PhysicalReal(dt)*other[k]);
        factor=minValue(factor,maxValue(0,minValue(1,available/(PhysicalReal(dt)*demand[k]))));
    }
    if(demandMass>0&&dt>0){
        const PhysicalReal inventory=phase*maxValue(0,v.rho[cell]-v.rhoMin)*volume;
        const PhysicalReal available=maxValue(0,inventory-PhysicalReal(dt)*otherMass);
        factor=minValue(factor,maxValue(0,minValue(1,available/(PhysicalReal(dt)*demandMass))));
    }
    progress[cell]=factor;
}
__global__ void prepareResidentSurfaceKernel(SharedGasDeviceView* state,const int* faces,
    int count,const CoupledSurfaceInput* geometry,const WallFaceSample* program,
    GasWallProgramPosition position,const PhysicalReal* progress,WallFaceSample* bounded,unsigned char* changed=nullptr,
    const CoupledGasInterval* interval=nullptr,int stage=0){
    if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
    position=coupledGasPosition(interval,stage,position);
    const int slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=count)return;
    auto& v=*state;const int face=faces[slot];
    auto w=sampleResidentGasWallFace(program,count,position,slot);
    PhysicalReal factor=progress?progress[v.faceOwner[face]]:1;
    if(v.gasBoundaryLayer.enabled&&v.gasSpecies.mechanism.reactionCount==0){
        const auto& model=v.gasBoundaryLayerModel;const int wallSlot=v.gasBoundaryLayer.faceSlot[face];
        if(wallSlot>=0&&model.matchingOffsets){
            for(int k=0;k<Ns;++k)if(w.speciesRate[k]+w.poreRate[k]<0){
                Real donor=0;
                for(int j=model.matchingOffsets[wallSlot];j<model.matchingOffsets[wallSlot+1];++j)
                    donor+=model.matchingWeights[j]*v.gasSpecies.rho[k*v.nCells+model.matchingCells[j]];
                if(donor==0)factor=0;
            }
        }
    }
    if(factor!=1){
        for(int k=0;k<Ns;++k){w.speciesRate[k]*=factor;
            w.poreRate[k]=w.poreSweepRate[k]+factor*(w.poreRate[k]-w.poreSweepRate[k]);}
        for(int k=0;k<Nc;++k)w.condensedRate[k]*=factor;
    }
    bounded[slot]=w;
    if(v.gasBoundaryLayer.enabled){
        const int wallSlot=v.gasBoundaryLayer.faceSlot[face];if(wallSlot<0)return;
        auto& in=v.gasBoundaryLayerModel.input[wallSlot];
        bool dirty=in.temperature!=w.temperature||in.prescribedTemperatureLow!=w.temperatureLow;
        in.prescribedTemperatureLow=w.temperatureLow;
        in.temperature=w.temperature;const PhysicalVec3 n={in.normal[0],in.normal[1],in.normal[2]};
        const auto velocity=w.velocity-n*dot(w.velocity,n)+n*w.normalVelocity;
        dirty=dirty||in.velocity[0]!=velocity.x||in.velocity[1]!=velocity.y||in.velocity[2]!=velocity.z;
        in.velocity[0]=velocity.x;in.velocity[1]=velocity.y;in.velocity[2]=velocity.z;
        const Real ratio=geometry[slot].area/v.magSf[face];
        for(int k=0;k<Ns;++k){const PhysicalReal flux=PhysicalReal((w.speciesRate[k]+w.poreRate[k])*ratio);
            dirty=dirty||in.massFlux[k]!=flux;in.massFlux[k]=flux;}
        if(changed)changed[wallSlot]=dirty;
    }
}
__global__ void applyCoupledSurfaceKernel(SharedGasDeviceView* state,const int* faces,int count,
    const CoupledSurfaceInput* supplied,const WallFaceSample* wallProgram,GasWallProgramPosition position,
    const PhysicsConfig* physics,Real dt,bool firstStage,std::uint64_t sequence,std::uint64_t geometryVersion,
    CoupledSurfaceRecord* records,const CoupledGasInterval* interval=nullptr,int stage=0,bool staged=false){
    if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
    if(!staged)position=coupledGasPosition(interval,stage,position);
    dt=ugkwp::gasResidentStepDt(*state,dt);
    if(interval){sequence=interval->sequence;geometryVersion=interval->geometry;}
    const int slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=count)return;
    auto& v=*state;auto& record=records[slot];
    if(firstStage)record=CoupledSurfaceRecord{};
    if(record.failed)return;
    const int face=faces[slot];const auto& geometry=supplied[slot];const auto w=sampleResidentGasWallFace(wallProgram,count,position,slot);
    const auto& p=*physics;
    if(firstStage){
        record.ablating=geometry.ablating;
        record.particleHeatAtBegin=v.particleWall.contactHeat(face);
        if(v.particleWall.impactMass)v.particleWall.impactMass[face]=0;
        if(v.particleWall.stripping)v.particleWall.stripping[face]={};
    }
    record.acceptedWall=w;
    record.sample=readCoupledSurfaceSample(v,face,p.singleGasSpecies);
    GasWallInput input;
    input.bulk=record.sample.primitive;input.gradient=record.sample.gradient;
    input.temperature=w.temperature;input.temperatureLow=w.temperatureLow;input.gasDistance=geometry.gasDistance;input.area=geometry.area;
    input.gasArea=v.magSf[face];input.dt=dt;input.normal=geometry.normal;input.velocity=w.velocity;
    if(v.particleWall.representedContactArea&&!ugkwp::wallHeatExposedFraction(input.gasArea,
        v.particleWall.representedContactArea[face],input.exposedGasHeatFraction)){
        record.failed=1;return;}

    record.bareFraction=input.exposedGasHeatFraction;
    input.primaryKind=w.primaryKind;input.normalSpeed=w.normalVelocity;input.sweptVolume=geometry.sweptVolume;
    PhysicalReal massFlux=0;
    for(int s=0;s<Ns;++s){input.speciesRate[s]=w.speciesRate[s];input.poreRate[s]=w.poreRate[s];input.poreSweepRate[s]=w.poreSweepRate[s];
        massFlux+=(w.speciesRate[s]+w.poreRate[s])*(input.area/input.gasArea);}
    if(v.gasBoundaryLayer.enabled){
        const int wallSlot=v.gasBoundaryLayer.faceSlot[face];
        if(wallSlot<0){record.failed=1;return;}
        if(!v.gasBoundaryLayer.exchange[wallSlot].ready){
            record.failed=2;record.wallTransportCode=v.gasBoundaryLayer.status[wallSlot];
            record.wallStatus=v.gasBoundaryLayerModel.status[wallSlot];return;
        }
        const auto& prepared=v.gasBoundaryLayerModel.input[wallSlot];
        input.normal={-v.Sfx[face]/input.gasArea,-v.Sfy[face]/input.gasArea,-v.Sfz[face]/input.gasArea};
        input.preparedLayer=&v.gasBoundaryLayerModel.output[wallSlot];
        input.preparedTemperatureLow=prepared.prescribedTemperatureLow;
        input.wallContext.matchingPressure=prepared.pressure;input.wallContext.matching=prepared.matching;
        input.preparedMatching=&prepared.matching;input.preparedMatchingPressure=&prepared.pressure;
        const auto& layer=*input.preparedLayer;const PhysicalVec3 outward=-input.normal;
        const PhysicalVec3 traceVelocity={layer.traceVelocity[0],layer.traceVelocity[1],layer.traceVelocity[2]};
        const PhysicalVec3 traction={layer.traction[0],layer.traction[1],layer.traction[2]};
        input.wallContext.mechanicalPressure=dot(record.sample.flux.momentum,outward)/input.gasArea
            +massFlux*dot(traceVelocity,outward)-dot(traction,outward);
        record.matching.pressure=prepared.pressure;record.matching.state=prepared.matching;
        record.matching.mechanicalPressure=input.wallContext.mechanicalPressure;
    }
    for(int c=0;c<Nc;++c)input.condensedRate[c]=w.condensedRate[c];
    auto identity=geometry.identity;identity.step=sequence;identity.geometry=geometryVersion;
    if(!evaluateGasWall(input,identity,p,record.rates)){record.failed=1;return;}
    const auto a=packetDelta(record.rates.primary).gas,c=packetDelta(record.rates.pore).gas;
    record.raw=(a+c)*(-PhysicalReal(1)/PhysicalReal(dt));
    record.raw.energy=-(a.energy+c.energy)/EnergyReal(dt);


    const PhysicalReal phase=ugkwp::gasCellAperture(v,v.faceOwner[face]);
    auto flux=record.raw*(PhysicalReal(1)/phase);
    flux.energy=record.raw.energy/EnergyReal(phase);
    v.gasPhiRho[face]=flux.mass;v.gasPhiRhoUx[face]=flux.momentum.x;v.gasPhiRhoUy[face]=flux.momentum.y;
    v.gasPhiRhoUz[face]=flux.momentum.z;v.gasPhiRhoE[face]=flux.energy;
    if(v.gasSpecies.mode!=ugkwp::GasMode::SingleLegacy)
        for(int s=0;s<Ns;++s)v.gasSpecies.flux[s*v.nFaces+face]=flux.species[s];
    if(firstStage){
        record.primary=scaledIntervalPacket(record.rates.primary,0);record.primary.consumerMask=ConsumeGas;
        record.pore=scaledIntervalPacket(record.rates.pore,0);record.pore.consumerMask=ConsumeGas;
    }
}
__global__ void accountCoupledSurfaceKernel(const SharedGasDeviceView* state,const int* faces,int count,
    const CoupledSurfaceInput* supplied,const WallFaceSample* wallProgram,GasWallProgramPosition position,
    const PhysicsConfig* physics,Real stageDt,Real ledgerDt,CoupledSurfaceRecord* records,
    const CoupledGasInterval* interval=nullptr,int stage=0){
    if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
    position=coupledGasPosition(interval,stage,position);
    stageDt=ugkwp::gasResidentStepDt(*state,stageDt);
    ledgerDt=ugkwp::gasResidentStepDt(*state,ledgerDt);
    const int slot=blockIdx.x*blockDim.x+threadIdx.x;if(slot>=count)return;
    auto& record=records[slot];if(record.failed)return;
    const auto& raw=record.raw;const auto now=readCoupledFaceFlux(*state,faces[slot],physics->singleGasSpecies);
    EnergyReal denominator=raw.energy,numerator=now.energy;
    if(absValue(raw.mass)>absValue(denominator)){denominator=raw.mass;numerator=now.mass;}
    for(int s=0;s<Ns;++s)if(absValue(raw.species[s])>absValue(denominator)){denominator=raw.species[s];numerator=now.species[s];}
    const PhysicalReal phase=ugkwp::gasCellAperture(*state,state->faceOwner[faces[slot]]);
    const EnergyReal scale=denominator==0?EnergyReal(1):numerator*EnergyReal(phase)/denominator;
    auto primary=scaledIntervalPacket(record.rates.primary,EnergyReal(ledgerDt)/EnergyReal(stageDt)*scale);primary.consumerMask=ConsumeGas;
    auto pore=scaledIntervalPacket(record.rates.pore,EnergyReal(ledgerDt)/EnergyReal(stageDt)*scale);pore.consumerMask=ConsumeGas;
    addIntervalPacket(record.primary,primary);addIntervalPacket(record.pore,pore);
    const auto& motion=physics->meshMotion;
    const int f=faces[slot];
    ugkwp::balanceFullAreaWallPressure(*state,f,phase);
    const PhysicalVec3 sf={state->Sfx[f],state->Sfy[f],state->Sfz[f]};
    const PhysicalReal area=state->magSf[f];
    const bool erode=motion.gasShear.rate>0&&record.ablating;
    auto* stripping=state->particleWall.stripping;
    if(erode||stripping){
        const auto tau=acceptedShear(record.rates.traction,sf,area,scale);
        if(!finite(tau)||tau<0){record.failed=1;return;}
        // Each RK stage contributes at its actual stress and exposed area.
        if(erode){
            const auto& wall=record.acceptedWall;
            const Real dm=shearMassOnBareArea(motion.gasShear,tau,area,wall.temperature,
                wall.temperatureLow,ledgerDt,record.bareFraction,wall.shearStrengthRatio);
            record.shearMass+=dm;
            if(!finite(record.shearMass)||dm<0){record.failed=1;return;}
        }
        if(stripping){
            auto& clock=stripping[f].exposureSeconds;
            clock+=shearExposureTime(tau,motion.shearDetachment,ledgerDt);
            if(!finite(clock)||clock<0){record.failed=1;return;}
        }
    }
    if(motion.gasLoads){
        const auto v=record.rates.trace.velocity;
        const PhysicalVec3 full={PhysicalReal(v.x*primary.mass-primary.momentum.x),
            PhysicalReal(v.y*primary.mass-primary.momentum.y),PhysicalReal(v.z*primary.mass-primary.momentum.z)};
        record.solidImpulse+=substrateImpulse(full,record.rates.traction,sf,area,record.bareFraction,ledgerDt,scale);
    }

    for(int s=0;s<Ns;++s){record.acceptedWall.speciesRate[s]*=scale;
        record.acceptedWall.poreRate[s]*=scale;record.acceptedWall.poreSweepRate[s]*=scale;}
    for(int c=0;c<Nc;++c)record.acceptedWall.condensedRate[c]*=scale;
    const auto& in=supplied[slot];const auto wall=sampleResidentGasWallFace(wallProgram,count,position,slot);
    record.radiationEnergy+=EnergyReal(ledgerDt)*EnergyReal(wall.radiationFlux)*EnergyReal(in.area);
    record.radiationReceiver=ConsumeSolid;
}
}
#endif
