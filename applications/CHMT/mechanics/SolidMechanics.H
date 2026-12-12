#pragma once
#include "core/HostState.H"
#include <iosfwd>
#include <memory>

namespace chmt {
class SolidMechanics {
    struct Implementation;
    std::unique_ptr<Implementation> data_;
public:
    SolidMechanics();
    ~SolidMechanics();
    bool equilibrium(const HostMesh& mesh,const std::vector<Vec3>& reference,
        const SolidMechanicsOptions&,const std::vector<Real>& thermalStrain,
        const std::vector<int>& loadedFaces,const std::vector<Vec3>& forces,
        std::vector<Vec3>& endpoint,std::string& error);
};
bool moveMaterialReference(const HostMesh&,const std::vector<Vec3>&,std::vector<Vec3>&,std::string&);
bool thermalEigenstrain(const HostState&,const PhysicsConfig&,std::vector<Real>&,std::string&);
bool writeSolidMechanics(std::ostream&,const HostState&,const ModelConfig&,std::string&);
}
