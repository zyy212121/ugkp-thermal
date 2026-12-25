#include "GpuSolidThermalProperties.H"
#include "ThermalHostDiagnostics.H"

#include "List.H"
#include "Tuple2.H"
#include "entry.H"
#include "error.H"

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace Foam
{
namespace gpuThermal
{
namespace
{
[[noreturn]] void propertiesFailure
(
    const word& propertyName,
    const std::string& reason
)
{
    throw GpuSolidThermalPropertiesError
    (
        std::string(propertyName.c_str()) + ": " + reason
    );
}

}

GpuSolidThermalProperties::PropertyModel
GpuSolidThermalProperties::readProperty
(
    const dictionary& propertiesDictionary,
    const word& propertyName
)
{
    const entry* const propertyEntry =
        propertiesDictionary.lookupEntryPtr(propertyName, false, false);
    if (propertyEntry == nullptr || !propertyEntry->isDict())
    {
        propertiesFailure(propertyName, "required property dictionary is missing");
    }

    const dictionary& propertyDictionary = propertyEntry->dict();
    if (!propertyDictionary.found("type", false, false))
    {
        propertiesFailure(propertyName, "required type entry is missing");
    }

    const word type(propertyDictionary.lookup<word>("type", false, false));
    PropertyModel property;
    property.name = propertyName;
    property.constant = false;
    property.clampOutOfBounds = false;
    property.constantValue = GpuReal(0);

    if (type == "constant")
    {
        if (!propertyDictionary.found("value", false, false))
        {
            propertiesFailure(propertyName, "constant property requires value");
        }

        property.constant = true;
        property.constantValue =
            propertyDictionary.lookup<scalar>("value", false, false);
        return property;
    }

    if (type != "table")
    {
        propertiesFailure
        (
            propertyName,
            "unsupported type '" + std::string(type.c_str())
          + "' (required constant or table)"
        );
    }

    if (!propertyDictionary.found("outOfBounds", false, false))
    {
        propertiesFailure
        (
            propertyName,
            "table requires explicit outOfBounds error or clamp"
        );
    }
    const word outOfBounds
    (
        propertyDictionary.lookup<word>("outOfBounds", false, false)
    );
    if (outOfBounds != "error" && outOfBounds != "clamp")
    {
        propertiesFailure
        (
            propertyName,
            "table requires outOfBounds error or clamp; warn/repeat are forbidden"
        );
    }
    property.clampOutOfBounds = (outOfBounds == "clamp");

    if (propertyDictionary.found("interpolationScheme", false, false))
    {
        const word interpolationScheme
        (
            propertyDictionary.lookup<word>
            (
                "interpolationScheme",
                false,
                false
            )
        );
        if (interpolationScheme != "linear")
        {
            propertiesFailure
            (
                propertyName,
                "v1 table interpolation is piecewise linear"
            );
        }
    }

    if (!propertyDictionary.found("values", false, false))
    {
        propertiesFailure(propertyName, "table requires embedded values");
    }

    List<Tuple2<scalar, scalar>> nodes;
    propertyDictionary.lookup("values", false, false) >> nodes;
    if (nodes.size() < 2)
    {
        propertiesFailure(propertyName, "table requires at least two nodes");
    }

    property.temperatures.setSize(nodes.size());
    property.values.setSize(nodes.size());
    forAll(nodes, nodeI)
    {
        const GpuReal temperature = nodes[nodeI].first();
        const GpuReal value = nodes[nodeI].second();

        if (!std::isfinite(temperature) || (nodeI && temperature <= property.temperatures[nodeI - 1]))
            propertiesFailure(propertyName, "table temperatures must be finite and strictly increasing in field precision");
        property.temperatures[nodeI] = temperature;
        property.values[nodeI] = value;
    }

    return property;
}

GpuReal GpuSolidThermalProperties::lowerBound
(
    const PropertyModel& property
)
{
    return property.constant
      ? -std::numeric_limits<GpuReal>::infinity()
      : property.temperatures.first();
}

ugkp::gpu::ThermalPropertyDeviceTable GpuSolidThermalProperties::view(const PropertyModel& p,int index)
{
    return {p.constant,p.clampOutOfBounds,index==3,p.constantValue,int(p.temperatures.size()),
            p.temperatures.begin(),p.values.begin()};
}

void GpuSolidThermalProperties::check
(
    const ugkp::gpu::ThermalPropertyStatus& status,GpuReal from,GpuReal to
) const
{
    const PropertyModel* properties[] = {&rho_,&Cp_,&kappa_,&emissivity_};
    if (status.error!=ugkp::gpu::ThermalPropertyError::None)
    {
        const char* name=status.property>=0 && status.property<4
            ? properties[status.property]->name.c_str() : "rhoCp";
        FatalErrorInFunction << "invalid consumed solid property " << name
            << " at T=" << status.temperature << " value=" << status.value
            << " interval=[" << from << ',' << to << "] kind=" << int(status.error)
            << exit(FatalError);
    }
    if (status.extrapolated && hostDiagnosticWarningsEnabled())
    {
        for(int index=0;index<4;++index)if(status.extrapolated & (1u<<index))
        {
            const auto& property=*properties[index];
            WarningInFunction << "finite solid table extrapolation for " << property.name
                << " interval=[" << from << ',' << to << "] range=["
                << property.temperatures.first() << ',' << property.temperatures.last() << "]\n";
        }
    }
}

GpuReal GpuSolidThermalProperties::evaluate
(
    const PropertyModel& property,int index,GpuReal temperature
) const
{
    ugkp::gpu::ThermalPropertyStatus status;
    const auto value=ugkp::gpu::thermalProperty(view(property,index),temperature,index,status);
    check(status,temperature,temperature);
    return value;
}

Field<GpuReal> GpuSolidThermalProperties::buildRhoCpKnotUnion
(
    const PropertyModel& rho,
    const PropertyModel& Cp
)
{
    std::vector<GpuReal> knots;
    knots.reserve
    (
        static_cast<std::size_t>
        (
            rho.temperatures.size() + Cp.temperatures.size()
        )
    );
    knots.insert
    (
        knots.end(),
        rho.temperatures.begin(),
        rho.temperatures.end()
    );
    knots.insert
    (
        knots.end(),
        Cp.temperatures.begin(),
        Cp.temperatures.end()
    );

    std::sort(knots.begin(),knots.end());
    knots.erase(std::unique(knots.begin(), knots.end()), knots.end());

    Field<GpuReal> result(static_cast<label>(knots.size()));
    forAll(result, knotI)
    {
        result[knotI] = knots[static_cast<std::size_t>(knotI)];
    }
    return result;
}

GpuReal GpuSolidThermalProperties::selectReferenceTemperature
(
    const PropertyModel& rho,
    const PropertyModel& Cp
)
{
    if (rho.constant && Cp.constant)
    {
        return GpuReal(0);
    }

    const GpuReal reference = std::max(lowerBound(rho), lowerBound(Cp));

    return reference;
}

GpuSolidThermalProperties::GpuSolidThermalProperties
(
    const dictionary& propertiesDictionary
)
:
    rho_(readProperty(propertiesDictionary, "rho")),
    Cp_(readProperty(propertiesDictionary, "Cp")),
    kappa_(readProperty(propertiesDictionary, "kappa")),
    emissivity_(readProperty(propertiesDictionary, "emissivity")),
    referenceTemperature_(selectReferenceTemperature(rho_, Cp_)),
    rhoCpKnots_(buildRhoCpKnotUnion(rho_, Cp_))
{
}

scalar GpuSolidThermalProperties::rho(const scalar inputTemperature) const
{
    return evaluate(rho_, 0, GpuReal(inputTemperature));
}

scalar GpuSolidThermalProperties::Cp(const scalar inputTemperature) const
{
    return evaluate(Cp_, 1, GpuReal(inputTemperature));
}

scalar GpuSolidThermalProperties::kappa(const scalar inputTemperature) const
{
    return evaluate(kappa_, 2, GpuReal(inputTemperature));
}

scalar GpuSolidThermalProperties::emissivity(const scalar inputTemperature) const
{
    return evaluate(emissivity_, 3, GpuReal(inputTemperature));
}

GpuReal GpuSolidThermalProperties::integrateRhoCp
(
    const GpuReal lowerTemperature,
    const GpuReal upperTemperature
) const
{
    ugkp::gpu::ThermalPropertyStatus status;
    const auto value=ugkp::gpu::thermalIntegral(deviceTables().data(),rhoCpKnots_.begin(),rhoCpKnots_.size(),
        lowerTemperature,upperTemperature,status);
    check(status,lowerTemperature,upperTemperature);
    return value;
}

scalar GpuSolidThermalProperties::Hv(const scalar inputTemperature) const
{
    const GpuReal temperature=GpuReal(inputTemperature);
    return integrateRhoCp(referenceTemperature_, temperature);
}

scalar GpuSolidThermalProperties::deltaHv(scalar next,scalar previous) const
{
    return integrateRhoCp(GpuReal(previous),GpuReal(next));
}

scalar GpuSolidThermalProperties::Csec(scalar trial,scalar previous) const
{
    ugkp::gpu::ThermalPropertyStatus status;
    const auto value=ugkp::gpu::thermalSecant(deviceTables().data(),rhoCpKnots_.begin(),rhoCpKnots_.size(),
        GpuReal(trial),GpuReal(previous),status);
    check(status,GpuReal(previous),GpuReal(trial));
    return value;
}

std::array<ugkp::gpu::ThermalPropertyDeviceTable,4>
GpuSolidThermalProperties::deviceTables() const
{
    std::array<ugkp::gpu::ThermalPropertyDeviceTable,4> tables{
        view(rho_,0),view(Cp_,1),view(kappa_,2),view(emissivity_,3)};
    return tables;
}

scalar GpuSolidThermalProperties::referenceTemperature() const noexcept
{
    return referenceTemperature_;
}

}
}
