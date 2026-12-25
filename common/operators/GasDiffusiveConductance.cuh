#pragma once

template<bool AlgebraicWall,class GasState>
__device__ inline GPU_OPERATOR_REAL gasDiffusiveConductance
(
    const GasState& s, int f, int owner, int neighbour, GPU_OPERATOR_REAL mu
)
{
    using R=GPU_OPERATOR_REAL;
    const int kind=neighbour>=0 ? 0 : s.riemannBoundaryKind[f];
    const int right=neighbour>=0 ? neighbour : owner;
    const R w=neighbour>=0 ? clampRange(s.faceWeight[f],R(0),R(1)) : R(1);
    R cpL=s.gasCp, cpR=s.gasCp, cvL=cpL-s.Rgas, cvR=cvL;
    if constexpr (ugkwp::GasStateTraits<GasState>::speciesCount>0) {
        if (ugkwp::mixtureGasActive(s)) {
            cpL=s.gasSpecies.heatCapacity[owner];
            cpR=s.gasSpecies.heatCapacity[right];
            cvL=cpL-s.gasSpecies.gasConstant[owner];
            cvR=cpR-s.gasSpecies.gasConstant[right];
        }
    }
    const R lambda=gasFaceMolecularConductivity(s,f,owner,neighbour,mu);
    R sigma=0;
    ugkwp::transport::EddyTransport<R> eddy{};
    if (s.sstConfigured) {
        if(kind!=2){
            eddy=ugkwp::transport::interpolateEddy<R>(w,s.rho[owner]*s.nut[owner],
                s.rho[right]*s.nut[right],cpL,cpR,s.turbulentPrandtl);
        }else if constexpr(AlgebraicWall){
            if(ugkwp::gaswall::algebraicFace(s,f)) {
                const auto wall=evaluateCompressibleSstWallFace(s,f,owner,mu);
                if(!wall.valid)return ugkwp::gasThermoDetail::invalidValue<R>();
                eddy={wall.dynamicViscosity,fmax(wall.excessConductivity,R(0))};
            }
        }
        const auto& p=s.sstCoefficients;
        sigma=fmax(fmax(p.alphaK1,p.alphaK2),fmax(p.alphaOmega1,p.alphaOmega2));
    }
    const R diagonal=ugkwp::transport::conductance<R>(mu,lambda,eddy,fmin(cvL,cvR),
        sigma,s.magSf[f],s.deltaCoeffs[f]);
    if (!(cvL>0 && cvR>0 && mu>=0 && lambda>=0 && eddy.viscosity>=0 &&
        eddy.conductivity>=0 && diagonal>=0) || !ugkwp::gasFinite(diagonal)) {
        ugkwp::gasRecordFaceFailure(s,f,ugkwp::GasTransportCode::InvalidThermodynamics);
        return ugkwp::gasThermoDetail::invalidValue<R>();
    }
    return diagonal;
}
