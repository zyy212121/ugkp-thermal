#ifndef GasRiemann_H
#define GasRiemann_H

#include "fvCFD.H"
#include "cyclicFvPatch.H"
#include "wallFvPatch.H"
#include "wedgeFvPatch.H"
#include "RiemannGasFlux.cuh"
#include <omp.h>

namespace Foam
{

class GasRiemann
{
    const fvMesh& mesh_;
    std::vector<double> face_;

    static void evaluate
    (
        const vector& n,
        const double rL, const vector& uL, const double pL, const vector& gL,
        const double rR, const vector& uR, const double pR, const vector& gR,
        const double gamma, const double rhoMin, const double pMin,
        double* out
    )
    {
        const ugkpriemann::Primitive L{rL, uL.x(), uL.y(), uL.z(), pL};
        const ugkpriemann::Primitive R{rR, uR.x(), uR.y(), uR.z(), pR};
        const ugkpriemann::FluxResult res = ugkpriemann::slau22FluxUnitNormal
        (
            L, R,
            ugkpriemann::DensityGradient{gL.x(), gL.y(), gL.z()},
            ugkpriemann::DensityGradient{gR.x(), gR.y(), gR.z()},
            n.x(), n.y(), n.z(), gamma, rhoMin, pMin
        );
        if (!res.valid)
        {
            FatalErrorInFunction << "SLAU2.2 flux invalid" << exit(FatalError);
        }
        for (int k = 0; k < 5; ++k) out[k] = res.flux[k];
        const double cL = std::sqrt(gamma*pL/rL), cR = std::sqrt(gamma*pR/rR);
        out[5] = std::max(std::abs(uL & n) + cL, std::abs(uR & n) + cR);
    }

public:

    explicit GasRiemann(const fvMesh& mesh)
    :
        mesh_(mesh),
        face_(6*mesh.nInternalFaces())
    {}

    void residual
    (
        const volScalarField& rho,
        const volVectorField& U,
        const volScalarField& p,
        const volVectorField& gradRho,
        const surfaceScalarField& alphaf,
        const volScalarField& alphac,
        const double gamma,
        const double rhoMin,
        const double pMin,
        scalarField& resM,
        vectorField& resU,
        scalarField& resE,
        scalarField& sumA,
        surfaceScalarField& phi
    )
    {
        const label nIF = mesh_.nInternalFaces();
        const labelUList& own = mesh_.owner();
        const labelUList& nei = mesh_.neighbour();
        const vectorField& Sf = mesh_.Sf().primitiveField();
        const scalarField& magSf = mesh_.magSf().primitiveField();
        const scalarField& af = alphaf.primitiveField();

        #pragma omp parallel for schedule(static)
        for (label f = 0; f < nIF; ++f)
        {
            const label o = own[f], q = nei[f];
            const vector n = Sf[f]/magSf[f];
            evaluate
            (
                n, rho[o], U[o], p[o], gradRho[o], rho[q], U[q], p[q], gradRho[q],
                gamma, rhoMin, pMin, &face_[6*f]
            );
        }

        resM = 0;
        resU = Zero;
        resE = 0;
        sumA = 0;
        scalarField& phiI = phi.primitiveFieldRef();
        for (label f = 0; f < nIF; ++f)
        {
            const double* F = &face_[6*f];
            const double A = magSf[f], w = af[f]*A;
            const label o = own[f], q = nei[f];
            const vector fu(F[1], F[2], F[3]);
            resM[o] += w*F[0]; resM[q] -= w*F[0];
            resU[o] += w*fu; resU[q] -= w*fu;
            resE[o] += w*F[4]; resE[q] -= w*F[4];
            sumA[o] += w*F[5]; sumA[q] += w*F[5];
            phiI[f] = F[0]*A;
        }

        forAll(mesh_.boundary(), pi)
        {
            const fvPatch& fp = mesh_.boundary()[pi];
            const labelUList& fc = fp.faceCells();
            const vectorField& Sb = fp.Sf();
            const scalarField& Ab = fp.magSf();
            scalarField& phiB = phi.boundaryFieldRef()[pi];
            const bool wall = isA<wallFvPatch>(fp);
            const bool wedge = isA<wedgeFvPatch>(fp);
            const bool coupled = fp.coupled();
            scalarField rR, pR;
            vectorField uR, gR;
            if (coupled)
            {
                rR = rho.boundaryField()[pi].patchNeighbourField();
                uR = U.boundaryField()[pi].patchNeighbourField();
                pR = p.boundaryField()[pi].patchNeighbourField();
                gR = gradRho.boundaryField()[pi].patchNeighbourField();
            }
            else
            {
                rR = rho.boundaryField()[pi];
                uR = U.boundaryField()[pi];
                pR = p.boundaryField()[pi];
            }
            const scalarField& afB = alphaf.boundaryField()[pi];
            forAll(fc, k)
            {
                const label o = fc[k];
                const vector n = Sb[k]/Ab[k];
                double F[6];
                double w;
                if (wall || wedge)
                {
                    F[0] = 0;
                    F[1] = p[o]*n.x();
                    F[2] = p[o]*n.y();
                    F[3] = p[o]*n.z();
                    F[4] = 0;
                    F[5] = 0;
                    w = wall ? Ab[k] : alphac[o]*Ab[k];
                }
                else if (coupled)
                {
                    evaluate(n, rho[o], U[o], p[o], gradRho[o], rR[k], uR[k], pR[k], gR[k],
                             gamma, rhoMin, pMin, F);
                    w = afB[k]*Ab[k];
                }
                else
                {
                    evaluate(n, rho[o], U[o], p[o], gradRho[o], rR[k], uR[k], pR[k], gradRho[o],
                             gamma, rhoMin, pMin, F);
                    w = alphac[o]*Ab[k];
                }
                resM[o] += w*F[0];
                resU[o] += w*vector(F[1], F[2], F[3]);
                resE[o] += w*F[4];
                sumA[o] += w*F[5];
                phiB[k] = F[0]*Ab[k];
            }
        }
    }
};

}

#endif
