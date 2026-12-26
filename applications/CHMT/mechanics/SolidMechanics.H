#pragma once
#include "core/HostState.H"
#include "mechanics/Window.H"
#include <iosfwd>
#include <memory>

namespace ugkp::gpu::geometry {struct Point;}
namespace chmt {
struct MechanicalField {
    Vec3 displacement{},diagonal{},shear{};
    Real vonMises=0;
};
struct MechanicalReport { int iterations=0;double relativeResidual=0;int failure=0; };

class SolidMechanics {
    struct Implementation;
    std::unique_ptr<Implementation> data_;
public:
    SolidMechanics();
    ~SolidMechanics();
    ugkp::gpu::geometry::Point* recessionEndpoint(std::size_t points);
    void enqueue(const HostState& base,bool receded,
        const ModelConfig&,MechanicalInput,Real dt,std::vector<SolidQ>* inventory=nullptr);
    // Optional signed work on the solid [J] in surface.solidFace order. Empty
    // unless thermal expansion uses the elastic solve with gas loading.
    bool collect(std::vector<Vec3>& endpoint,std::vector<Vec3>* reference,MechanicalReport&,std::string&,
        std::vector<Real>* normalWork=nullptr);
    const ugkp::gpu::geometry::Point* residentEndpoint()const;
    void snapshot(const HostState&,const ModelConfig&,std::vector<MechanicalField>&);
};
bool writeSolidMechanics(std::ostream&,const std::vector<MechanicalField>&,std::string&);
}
