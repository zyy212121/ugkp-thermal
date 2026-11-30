#ifndef UGKP_GPU_MIE_OPTICAL_PROPERTIES_H
#define UGKP_GPU_MIE_OPTICAL_PROPERTIES_H
#include "RadiationPrecision.H"
#include "MieOpticalMath.H"
#include "CompensatedArithmetic.H"
#include <memory>
#include <vector>
namespace ugkp { namespace gpu {
struct MieOpticalTable {
    std::vector<RadiationReal> temperature,diameter,mu,band,absorption,scattering,extinction,phase;
    MieOpticalTableView view()const{return {int(temperature.size()),int(diameter.size()),int(mu.size()),
        temperature.data(),diameter.data(),mu.data(),band.data(),absorption.data(),scattering.data(),extinction.data(),phase.data()};}
};
using MiePhaseScale = CompensatedValue<RadiationReal>;
struct MiePhaseMetrics {RadiationReal rowError=0,columnError=0,scalingCorrection=0;int iterations=0;};
class MieOpticalProperties {
    struct Implementation;std::unique_ptr<Implementation> data_;
public:
    explicit MieOpticalProperties(const MieOpticalTable&);
    ~MieOpticalProperties();


    void balance(const std::vector<MieOpticalQuery>&,const std::vector<RadiationReal>& weights,
        const std::vector<RadiationReal>& directionCosines,RadiationReal tolerance,int maximumIterations,
        std::vector<RadiationReal>& scaling,std::vector<MiePhaseMetrics>&);
    void balance(const std::vector<MieOpticalQuery>&,const std::vector<RadiationReal>& weights,
        const std::vector<RadiationReal>& directionCosines,RadiationReal tolerance,int maximumIterations,
        std::vector<MiePhaseScale>& scaling,std::vector<MiePhaseMetrics>&);
    MieOpticalTableView deviceTable() const noexcept;
    void evaluate(const std::vector<MieOpticalQuery>&,std::vector<MieOpticalResult>&);
};
}}
#endif
