#ifndef CHMT_GPU_MATERIAL_THERMAL_BACKEND_H
#define CHMT_GPU_MATERIAL_THERMAL_BACKEND_H
#include "materials/MaterialCaloric.H"
#include <memory>
#include <vector>
namespace chmt {
struct MaterialConductionInventory {
    PhysicalReal condensed[Nc]{},pore[Ns]{},porosity=0;
    CHMT_HD MaterialConductionInventory& operator=(const SolidQ& q){
        porosity=PhysicalReal(q.porosity);
        for(int i=0;i<Nc;++i)condensed[i]=PhysicalReal(q.condensed[i]);
        for(int i=0;i<Ns;++i)pore[i]=PhysicalReal(q.pore[i]);return *this;
    }
};

struct MaterialThermalInput {
    MaterialCaloric caloric;
    MaterialConductionInventory inventory;
    PhysicalReal anchor=0,target=0,nativeVolume=0,materialVolume=0;
};
struct MaterialThermalCoefficients {
    PhysicalReal capacity=0,source=0,conductivity=0,porosity=0,rawPorosity=0;
    int error=0;
};
CHMT_HD inline MaterialThermalCoefficients materialThermalCoefficients(const MaterialThermalInput& input,
    PhysicalReal temperature,PhysicalReal dt,const PhysicsConfig& p){
    MaterialThermalCoefficients out;
    const PhysicalReal cs=input.caloric.secant<false>(temperature,input.anchor);
    if(!(cs>0)||!std::isfinite(cs)){out.error=1;return out;}
    out.capacity=cs/input.nativeVolume;
    out.source=(input.target-input.caloric.energy<false>(input.anchor)+cs*input.anchor)/(input.nativeVolume*dt);
    PhysicalReal occupied=0,k=0,poreMass=0;
    for(int j=0;j<Nc;++j){if(input.inventory.condensed[j]==0)continue;
        const PhysicalReal v=input.inventory.condensed[j]/PhysicalReal(p.condensed[j].rho);occupied+=v;k+=v*PhysicalReal(p.condensed[j].conductivity)/input.materialVolume;}
    for(int j=0;j<Ns;++j)poreMass+=input.inventory.pore[j];
    out.rawPorosity=1-occupied/input.materialVolume;
    if(hasThermalExpansion(p.meshMotion.policy) && occupied>0){
        out.rawPorosity=input.inventory.porosity;
        k*=((1-out.rawPorosity)*input.materialVolume)/occupied;
    }
    out.porosity=out.rawPorosity;
    if(!std::isfinite(out.porosity)){out.error=2;return out;}
    out.porosity=std::fmax(PhysicalReal(0),std::fmin(PhysicalReal(1),out.porosity));
    if(p.constitutive.conductivityTemperatureCoefficient!=0){
        k*=thermalConductivityRatio(p.constitutive,Real(temperature)-p.meshMotion.referenceTemperature);
        if(!std::isfinite(k)||k<0){out.error=2;return out;}
    }
    out.conductivity=k+(poreMass>0?out.porosity*PhysicalReal(p.gasConductivity):0);
    return out;
}
class MaterialThermalBackend {
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    MaterialThermalBackend();
    ~MaterialThermalBackend();
    bool begin(const std::vector<MaterialThermalInput>&,const PhysicsConfig&,std::string& error);
    bool evaluate(const std::vector<Real>& temperature,Real dt,std::vector<MaterialThermalCoefficients>&,std::string& error);
};
}
#endif
