#pragma once
#include "Definition.H"
#include "gasBoundary/TotalStateDiagnostic.H"
namespace ugkp { namespace boundary {
template<class R> struct PrimitiveT {
    using Real=R;
    R rho,ux,uy,uz,p,T;
};
using Primitive=PrimitiveT<double>;

template<int N,class Real>
UGKP_RESIDENT_BOUNDARY_HD inline bool evaluateComposition(
    const View& program,int first,GpuTime time,int face,int stride,
    Real* fractions,diagnostics::DeviceContext* context)
{
    using namespace diagnostics;
    const auto fail=[&](int species,Real value){
        const auto code=std::isfinite(value)?Code::InvalidPhysicalState:Code::NonFinite;
        recordFatal(context,makeRecord(code,2677,26,0,EntityKind::Face,face,species,
            value,species<0?1:0,1,Quantity::MassFraction));
        return false;
    };
    Real sum=0;
    for(int k=0;k<N;++k){
        Real& y=fractions[k*stride+face];
        y=Real(evaluate(program,first+k,time,y));
        if(!(y>=Real(0)&&y<=Real(1)))return fail(k,y);
        sum+=y;
    }
    return std::abs(sum-Real(1))<=Real(16*N)*std::numeric_limits<Real>::epsilon()
        ||fail(-1,sum);
}



template<class R>
UGKP_RESIDENT_BOUNDARY_HD inline bool totalState(const Face& f,const R* values,
    const PrimitiveT<R>& owner,typename PrimitiveT<R>::Real gasConstant,
    typename PrimitiveT<R>::Real nx,typename PrimitiveT<R>::Real ny,typename PrimitiveT<R>::Real nz,
    typename PrimitiveT<R>::Real meshNormal,PrimitiveT<R>& out) {
    out=owner;
    const R un=owner.ux*nx+owner.uy*ny+owner.uz*nz;
    const bool inflow=un-meshNormal<0;
    if(f.uMode==int(Velocity::Fixed)||(f.uMode==int(Velocity::InletOutlet)&&inflow)) {
        out.ux=values[Ux];out.uy=values[Uy];out.uz=values[Uz];
    } else if(f.uMode==int(Velocity::PressureInletOutlet)&&inflow) {
        const R tangentNormal=values[Ux]*nx+values[Uy]*ny+values[Uz]*nz;
        out.ux=un*nx+values[Ux]-tangentNormal*nx;
        out.uy=un*ny+values[Uy]-tangentNormal*ny;
        out.uz=un*nz+values[Uz]-tangentNormal*nz;
    }
    const R kinetic=inflow?R(.5)*(out.ux*out.ux+out.uy*out.uy+out.uz*out.uz):0;



    const R pressureKinetic=kinetic-(inflow&&f.uMode==int(Velocity::PressureInletOutlet)
        ?R(.5)*(values[Ux]*values[Ux]+values[Uy]*values[Uy]+values[Uz]*values[Uz]):0);
    if(f.tMode==int(Scalar::Fixed))out.T=values[Temperature];
    if(f.tMode==int(Scalar::Total))
        out.T=values[Temperature]-kinetic*(R(f.temperatureGamma)-1)/(R(f.temperatureGamma)*gasConstant);
    if(!(out.T>0)||!(gasConstant>0))return false;
    if(f.pMode==int(Scalar::Fixed))out.p=values[Pressure];
    if(f.pMode==int(Scalar::Total)) {
        const R psi=1/(gasConstant*out.T);
        if(f.compressiblePressure&&R(f.pressureGamma)>1) {
            const R g=(R(f.pressureGamma)-1)/R(f.pressureGamma);
            out.p=values[Pressure]/std::pow(1+psi*g*pressureKinetic,1/g);
        } else out.p=values[Pressure]/(1+psi*pressureKinetic);
    } else if(f.rhoMode&& !f.pMode)out.p=values[Density]*gasConstant*out.T;
    out.rho=out.p/(gasConstant*out.T);
    return out.p>0&&out.rho>0&&std::isfinite(out.rho)&&std::isfinite(out.p)&&std::isfinite(out.T)
        &&std::isfinite(out.ux)&&std::isfinite(out.uy)&&std::isfinite(out.uz);
}
}}
