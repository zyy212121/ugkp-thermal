#pragma once
#include "core/Types.H"
#include <vector>

namespace chmt {
struct MechanicalBoundary {
    enum class Support { Free, Fixed, Roller };
    Support support=Support::Free;
    bool geometricSymmetry=false;
    Vec3 traction{};
    Real pressure=0;
};
struct SolidMechanicsOptions {
    Real youngModulus=0,poissonRatio=0;
    std::vector<MechanicalBoundary> boundaries;
};
}
