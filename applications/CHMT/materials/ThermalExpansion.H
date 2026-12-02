#pragma once
#include "materials/Thermodynamics.H"
#include "core/HostState.H"
#include <cmath>
#include <vector>

namespace chmt {
struct ThermalExpansionConnectivity {
    std::vector<int> component;
    int bodies=0;
    std::uint64_t hash=0;
    bool update(const HostMesh& mesh,std::string& error){
        const std::size_t cells=mesh.volumes.size();
        if(mesh.topologyHash&&hash==mesh.topologyHash&&component.size()==cells)return true;
        hash=0;bodies=0;component.assign(cells,-1);
        std::vector<int> pending;
        for(std::size_t start=0;start<cells;++start){
            if(component[start]>=0)continue;
            const int body=bodies++;
            component[start]=body;pending.push_back(int(start));
            while(!pending.empty()){
                const int c=pending.back();pending.pop_back();
                const int first=mesh.cellFaceOffsets[c],end=mesh.cellFaceOffsets[c+1];
                if(first<0||end<first||std::size_t(end)>mesh.cellFaces.size()){error="invalid thermal expansion cell incidence";return false;}
                for(int k=first;k<end;++k){
                    const int f=mesh.cellFaces[k];
                    if(f<0||std::size_t(f)>=mesh.owner.size()){error="invalid thermal expansion face incidence";return false;}
                    int other=mesh.owner[f]==c?mesh.neighbour[f]:mesh.owner[f];
                    if(other<0&&!mesh.periodicPartner.empty()&&mesh.periodicPartner[f]>=0){
                        const int mate=mesh.periodicPartner[f];
                        if(std::size_t(mate)>=mesh.owner.size()){error="invalid thermal expansion cyclic pair";return false;}
                        other=mesh.owner[mate];
                    }
                    if(other>=int(cells)){error="invalid thermal expansion neighbour";return false;}
                    if(other>=0&&component[other]<0){component[other]=body;pending.push_back(other);}
                }
            }
        }
        hash=mesh.topologyHash;return true;
    }
};

// The bulk constitutive law fixes the volume of each connected body. Normal
// motion is uniform on its free interface; the mesh solver distributes motion
// inside it. This kinematic closure requires no elastic moduli or stresses.
inline bool thermalExpansionTargets(const HostState& base,const std::vector<SolidQ>& heated,
    const PhysicsConfig& physics,ThermalExpansionConnectivity& topology,std::vector<Real>& targets,std::string& error)
{
    const auto& mesh=base.solidMesh;
    const auto& surface=base.surface;
    const std::size_t cells=base.solid.size();
    if(heated.size()!=cells||mesh.volumes.size()!=cells||mesh.cellFaceOffsets.size()!=cells+1
        ||mesh.owner.size()!=mesh.neighbour.size()||(!mesh.periodicPartner.empty()&&mesh.periodicPartner.size()!=mesh.owner.size())
        ||mesh.cellFaceOffsets.front()!=0||mesh.cellFaceOffsets.back()!=int(mesh.cellFaces.size())
        ||surface.solidCell.size()!=surface.solidFace.size()||surface.area.size()!=surface.solidFace.size()){
        error="thermal expansion requires a consistent solid and surface topology";return false;
    }
    if(!topology.update(mesh,error))return false;
    const auto& component=topology.component;
    std::vector<long double> change(topology.bodies),area(topology.bodies);
    for(std::size_t c=0;c<cells;++c){
        const int body=component[c];
        const auto& previous=base.solid[c];
        const auto& current=heated[c];
        bool unchanged=previous.energy==current.energy;
        for(int k=0;k<Nc;++k){
            if(previous.condensed[k]!=current.condensed[k]){error="thermal expansion requires unchanged condensed mass";return false;}
        }
        for(int k=0;k<Ns;++k)unchanged=unchanged&&previous.pore[k]==current.pore[k];
        if(unchanged)continue;
        const long double solidFraction=1.0L-previous.porosity;
        if(!std::isfinite(solidFraction)||solidFraction<=0||solidFraction>1){
            error="thermal expansion requires a positive condensed fraction";return false;
        }
        long double referenceVolume=0;
        for(int k=0;k<Nc;++k)if(previous.condensed[k]!=0)
            referenceVolume+=static_cast<long double>(previous.condensed[k])/physics.condensed[k].rho;
        Real oldTemperature=0,newTemperature=0;
        if(!(referenceVolume>0)||!std::isfinite(referenceVolume)
            ||!recoverSolid(previous,physics,oldTemperature)||!recoverSolid(current,physics,newTemperature)){
            error="thermal expansion could not recover temperature or reference volume";return false;
        }
        const long double beta=physics.meshMotion.volumetricExpansionCoefficient;
        if(oldTemperature!=newTemperature){
            const long double startFactor=std::exp(beta*(static_cast<long double>(oldTemperature)-physics.meshMotion.referenceTemperature));
            const long double increment=std::expm1(beta*(static_cast<long double>(newTemperature)-oldTemperature));
            change[body]+=(referenceVolume/solidFraction)*startFactor*increment;
            if(!std::isfinite(change[body])||!std::isfinite(startFactor)||!(startFactor>0)
                ||!std::isfinite(increment)||!(increment>-1)){
                error="thermal expansion produced an unrepresentable bulk volume";return false;
            }
        }
    }
    for(std::size_t f=0;f<surface.area.size();++f){
        const int c=surface.solidCell[f];
        const int face=surface.solidFace[f];
        if(c<0||std::size_t(c)>=cells||face<0||std::size_t(face)>=mesh.owner.size()
            ||mesh.owner[face]!=c||mesh.neighbour[face]>=0||!(surface.area[f]>0)||!finite(surface.area[f])){
            error="invalid free interface for thermal expansion";return false;
        }
        area[component[c]]+=surface.area[f];
    }
    for(std::size_t b=0;b<change.size();++b)if(change[b]!=0&&!(area[b]>0)){
        error="a thermally expanding connected solid has no free interface";return false;
    }
    targets.resize(surface.area.size());
    for(std::size_t f=0;f<targets.size();++f){
        const int body=component[surface.solidCell[f]];
        targets[f]=static_cast<Real>(change[body]*(static_cast<long double>(surface.area[f])/area[body]));
        if(!finite(targets[f])){error="thermal expansion face volume exceeds geometry precision";return false;}
    }
    return true;
}
}
