struct SolidQ { Real condensed[Nc]{},progress[Nr]{},pore[Ns]{},energy=0,porosity=0; };
struct SurfaceFront {
    Vec3 baseVelocity{},normal{};
    Real area=0,normalVelocity=0,solidNormalVelocity=0,solidFront=0,gasFront=0;
};
