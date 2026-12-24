struct SolidQ { PhysicalReal condensed[Nc]{},progress[Nr]{},pore[Ns]{},porosity=0; EnergyReal energy=0; };
struct SurfaceFront {
    PhysicalVec3 baseVelocity{},normal{};
    Real area=0,solidFront=0,gasFront=0;
    PhysicalReal normalVelocity=0,solidNormalVelocity=0;
};
