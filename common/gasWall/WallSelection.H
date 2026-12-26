#pragma once
#include "WallFamily.H"
#include <vector>

namespace ugkwp::gaswall {

// Host addressing. A single owner face allows the common wall kernels to avoid
// scanning every cell stencil. Corners and split polygons use all adjacent walls.
struct WallSelection
{
    int internal=0;
    bool mixed=false;
    WallFamily aggregate=WallFamily::LowRe;
    std::vector<int> boundary, ownerFace, layerFaces;
    WallFamily at(int face) const { return WallFamily(boundary.at(face-internal)); }
};
}
