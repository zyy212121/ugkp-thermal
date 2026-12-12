// g++ -std=c++17 -Icommon tool/CHMT/particle_erosion_test.C -o particle_erosion_test
#include "ParticleWallCoverage.H"
#include "wall/ParticleImpactErosion.H"
#include <cmath>
#include <iostream>
#include <stdexcept>

static void check(double actual, double expected, const char* label, double rel=1e-12)
{
    if (!std::isfinite(actual) || std::abs(actual-expected)>rel*std::abs(expected))
        throw std::runtime_error(label);
}

template<class Real>
static void coverage()
{
    const Real limit=Real(0.547);
    auto accept=[&](Real occupied, bool solid) {
        return ugkp::wallImpactAcceptance(occupied,limit,solid);
    };
    check(accept(0,false),1,"bare liquid");
    check(accept(0,true),1,"bare solid");
    check(accept(limit/2,false),0.5,"liquid half capacity");
    check(accept(limit,false),0,"liquid saturation");
    check(accept(limit,true),0.453,"solid at liquid saturation",1e-6);
    check(accept(Real(0.75),true),0.25,"solid above liquid saturation");
    check(accept(1,true),0,"solid full");
    check(accept(Real(1.1),true),0,"solid overfull");
    check(ugkp::wallBareFraction(Real(0),Real(4)),1,"uncovered face");
    check(ugkp::wallBareFraction(Real(3),Real(4)),0.25,"covered face");
    check(ugkp::wallBareFraction(Real(5),Real(4)),0,"overfull face");
}

int main()
{
    coverage<float>();
    coverage<double>();
    ugkp::thermal::ParticleErosionLaw law;
    constexpr double m=1e-10, d=20e-6;
    auto loss=[&](double mass,double diameter,double speed,double closing) {
        return ugkp::thermal::particleImpactErosionMass(law,mass,diameter,speed*speed,closing);
    };
    check(loss(m,d,10,10),0,"disabled");
    law={0.02,10,d,2,0.5,2,2,1};
    const double ref=m*law.referenceYield;
    check(loss(m,d,10,10),ref,"normal incidence");
    check(loss(m,d,10,5),0.5*ref,"30 degree incidence");
    check(loss(m,d,10,0),0,"grazing");
    check(loss(m,d,10,-5),0,"departing");
    check(loss(m,d,0,0),0,"at rest");
    check(loss(m,d,20,20),4*ref,"speed exponent");
    check(loss(m,4*d,10,10),2*ref,"diameter exponent");
    check(loss(3*m,d,10,10),3*ref,"parcel multiplicity");
    std::cout<<"PASS phase coverage, bare area and Oka impact mass\n";
}
