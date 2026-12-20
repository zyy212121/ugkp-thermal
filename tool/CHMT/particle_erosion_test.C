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
    check(accept(limit/2,false),0.1875675234375,"liquid half capacity",1e-6);
    check(accept(Real(0.5),false),0.00083903,"disc insertion at 50 percent",1e-5);
    check(accept(Real(0.1),false),0.634,"disc insertion at 10 percent",0.03);
    check(accept(Real(0.4),false),0.03084,"disc insertion at 40 percent",0.03);
    check(accept(Real(-0.1),false),1,"negative roundoff");
    check(accept(Real(0.8),false),0,"liquid overfull");
    check(ugkp::wallContactAreaScale(Real(0.8),Real(1)),1,"spreading past RSA limit");
    check(ugkp::wallContactAreaScale(Real(1),Real(1)),1,"full contact area");
    check(ugkp::wallContactAreaScale(Real(2.5),Real(2)),0.8,"overlapping contacts",1e-6);
    check(ugkp::wallLensAreaScale(Real(0.8),Real(2),Real(1)),0.1,"lens on bare area",1e-6);
    Real previous=Real(1);
    for (int j=0; j<=10000; ++j)
    {
        const Real occupied=Real(j)/Real(10000);
        const Real value=accept(occupied,false);
        if (!(value>=Real(0) && value<=previous))
            throw std::runtime_error("liquid acceptance bounds or monotonicity");
        previous=value;
        check(accept(occupied,true),Real(1)-occupied,"solid uses bare fraction");
    }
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
    law.referenceYield=0.02;
    law.referenceSpeed=10;
    law.referenceDiameter=d;
    const double anchor=m*law.referenceYield;
    check(loss(m,d,10,10),anchor,"normal reference");
    check(loss(m,d,10,5),2.5*anchor,"oblique reference");
    check(loss(m,d,10,0),0,"tangential contact");
    check(loss(m,d,10,-1),0,"receding");
    check(loss(m,d,10,10.0000001),anchor,"rounded normal");
    check(loss(m,2*d,10,5),anchor*2.5*std::pow(2.,0.19),"size correction");
    check(loss(3*m,d,10,5),anchor*7.5,"oblique multiplicity");
    for(double p:{1.5,2.0,2.35,3.0})for(double q:{1.7,2.0,2.6}){
        law.velocityExponent=p;
        law.cuttingVelocityExponent=q;
        law.yieldRatio30=2.25;
        for(double u:{0.4,1.,3.}){
            const double normal=loss(m,d,10*u,10*u);
            const double oblique=loss(m,d,10*u,5*u);
            check(normal,anchor*std::pow(u,p),"deformation exponent");
            check(oblique/normal,0.25+2*std::pow(u,q-p),"speed-angle coupling");
            for(double angle:{0.01,0.3,0.7,1.1,1.5}){
                const double s=std::sin(angle),c=std::cos(angle);
                const double cut=std::sqrt(2*s)*std::pow(c/std::sqrt(0.75),1.5);
                check(loss(m,d,10*u,10*u*s),normal*s*s+2*anchor*std::pow(u,q)*cut,"angle curve");
            }
        }
    }
    law.yieldRatio30=0.25;
    check(loss(m,d,10,5),anchor/4,"deformation only");
    law={0.02,10,d,2,0.5,2,2,1,ugkp::thermal::ParticleErosionModel::Oka};
    const double ref=m*law.referenceYield;
    check(loss(m,d,10,10),ref,"normal incidence");
    check(loss(m,d,10,5),0.5*ref,"30 degree incidence");
    check(loss(m,d,10,0),0,"grazing");
    check(loss(m,d,10,-5),0,"departing");
    check(loss(m,d,0,0),0,"at rest");
    check(loss(m,d,20,20),4*ref,"speed exponent");
    check(loss(m,4*d,10,10),2*ref,"diameter exponent");
    check(loss(3*m,d,10,10),3*ref,"parcel multiplicity");
    std::cout<<"PASS phase coverage, bare area, cutting/deformation and Oka impact mass\n";
}
