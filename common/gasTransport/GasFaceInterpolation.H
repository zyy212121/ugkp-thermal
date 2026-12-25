#pragma once
#include "GasModel.H"

namespace ugkwp {

template<class R>
UGKWP_GAS_HD inline R physicalFaceTemperature(R centre, R adjacent, R centreWeight)
{
    return centreWeight*centre+(R(1)-centreWeight)*adjacent;
}
}
