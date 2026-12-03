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
    const PhysicsConfig& physics,ThermalExpansionConnectivity& topology,std::vector<Real>& targets,std::string& error,
    const std::vector<Real>& removedReferenceVolume={},const SurfaceMesh* exposedSurface=nullptr)
{
    const auto& mesh=base.solidMesh;
    const auto& surface=exposedSurface?*exposedSurface:base.surface;
    const std::size_t cells=base.solid.size();
    if((!removedReferenceVolume.empty()&&removedReferenceVolume.size()!=cells)
        ||heated.size()!=cells||mesh.volumes.size()!=cells||mesh.cellFaceOffsets.size()!=cells+1
        ||mesh.owner.size()!=mesh.neighbour.size()||(!mesh.periodicPartner.empty()&&mesh.periodicPartner.size()!=mesh.owner.size())
        ||mesh.cellFaceOffsets.front()!=0||mesh.cellFaceOffsets.back()!=int(mesh.cellFaces.size())
        ||surface.solidCell.size()!=surface.solidFace.size()||surface.area.size()!=surface.solidFace.size()){
        error="thermal expansion requires a consistent solid and surface topology";return false;
    }
    if(!topology.update(mesh,error))return false;
    const auto& component=topology.component;
    std::vector<long double> change(topology.bodies),area(topology.bodies);
    const bool coupled=hasSurfaceRecession(physics.meshMotion.policy);
    const long double beta=physics.meshMotion.volumetricExpansionCoefficient;
    const long double reference=physics.meshMotion.referenceTemperature;
    bool redistributes=coupled && !removedReferenceVolume.empty();
    if(coupled && !redistributes)for(std::size_t c=0;c<cells && !redistributes;++c){
        redistributes=heated[c].porosity!=base.solid[c].porosity;
        for(int k=0;k<Nc;++k)redistributes|=heated[c].condensed[k]!=base.solid[c].condensed[k];
    }
    struct RetainedBulk {
        Real anchor=0;
        long double volume=0,thermalMoment=0,volumeChange=0;
    };
    std::vector<RetainedBulk> retained(redistributes?topology.bodies:0);
    for(std::size_t c=0;c<cells;++c){
        const int body=component[c];
        const auto& previous=base.solid[c];
        const auto& current=heated[c];
        const Real removed=removedReferenceVolume.empty()?0:removedReferenceVolume[c];
        bool unchanged=previous.energy==current.energy && previous.porosity==current.porosity && removed==0;
        for(int k=0;k<Nc;++k)if(previous.condensed[k]!=current.condensed[k]){
            if(!coupled){error="thermal expansion requires unchanged condensed mass";return false;}
            unchanged=false;
        }
        for(int k=0;k<Ns;++k)unchanged=unchanged&&previous.pore[k]==current.pore[k];
        if(unchanged && !redistributes)continue;
        const long double oldFraction=1.0L-previous.porosity;
        const long double newFraction=coupled?1.0L-current.porosity:oldFraction;
        if(!(oldFraction>0 && oldFraction<=1 && newFraction>0 && newFraction<=1)){
            error="thermal expansion requires a positive condensed fraction";return false;
        }
        long double oldVolume=0,newVolume=0;
        for(int k=0;k<Nc;++k){
            if(previous.condensed[k]==0 && current.condensed[k]==0)continue;
            const long double density=physics.condensed[k].rho;
            oldVolume+=previous.condensed[k]/density;
            newVolume+=current.condensed[k]/density;
        }
        oldVolume/=oldFraction;
        newVolume/=newFraction;
        Real oldTemperature=0,newTemperature=0;
        if(!(oldVolume>0 && newVolume>0)||!std::isfinite(oldVolume)||!std::isfinite(newVolume)
            ||!recoverSolid(previous,physics,oldTemperature)||(!unchanged && !recoverSolid(current,physics,newTemperature))){
            error="thermal expansion could not recover temperature or reference volume";return false;
        }
        if(unchanged)newTemperature=oldTemperature;
        const long double startFactor=std::exp(beta*(oldTemperature-reference));
        const long double increment=std::expm1(beta*(static_cast<long double>(newTemperature)-oldTemperature));
        change[body]+=newVolume*startFactor*increment;
        if(redistributes){
            // Compare the volume-weighted dilation of the same retained body
            // before and after ALE remapping. The anchor only conditions the sum.
            auto& bulk=retained[body];
            if(bulk.anchor==0)bulk.anchor=oldTemperature;
            const long double fromAnchor=-startFactor*std::expm1(beta*(static_cast<long double>(bulk.anchor)-oldTemperature));
            const long double oldRetained=oldVolume-removed;
            const long double difference=newVolume-oldRetained;
            bulk.volume+=oldRetained;
            bulk.thermalMoment+=oldRetained*fromAnchor;
            bulk.volumeChange+=difference;
            change[body]+=difference*fromAnchor;
        }
        if(!std::isfinite(change[body])||!std::isfinite(startFactor)||!(startFactor>0)
            ||!std::isfinite(increment)||!(increment>-1)){
            error="thermal expansion produced an unrepresentable bulk volume";return false;
        }
    }
    for(std::size_t body=0;body<retained.size();++body){
        const auto& bulk=retained[body];
        if(!(bulk.volume>0)){error="no retained material volume for coupled thermal motion";return false;}
        change[body]-=bulk.volumeChange*(bulk.thermalMoment/bulk.volume);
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
