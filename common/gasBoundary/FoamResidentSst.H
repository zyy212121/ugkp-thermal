#pragma once
#include "FoamSstPatch.H"
#include "FoamMomentumTransportInput.H"
#include "FoamGpuReadView.H"
#include "gasNumerics/SstConfiguration.H"
#include "wallPolyPatch.H"
#include "wallDist.H"
#include "../gasWall/WallSelection.H"

namespace Foam {

class ResidentSstInput
{
    const volScalarField& k_;
    const volScalarField& omega_;
    const volScalarField* distance_;
    const ugkp::solverControls::FoamSstCoefficients& coefficients_;
    const int treatment_;
    const ugkwp::gaswall::WallSelection& walls_;
    const scalar kappa_,E_,cmu_;

public:
    ResidentSstInput
    (
        const volScalarField& k,const volScalarField& omega,const bool active,
        const ugkp::solverControls::FoamSstCoefficients& coefficients,
        const label treatment,const word& name,scalar kappa,scalar E,scalar cmu,
        const ugkwp::gaswall::WallSelection& walls
    )
    :
        k_(k),omega_(omega),distance_(active ? &wallDist::New(k.mesh()).y() : nullptr),
        coefficients_(coefficients),treatment_(gpuHostValue<int>(treatment)),
        walls_(walls),kappa_(kappa),E_(E),cmu_(cmu)
    {
        if (active)
            Info<< "Gas turbulence RAS kOmegaSST defaultWallTreatment=" << name
                << " wallKappa=" << kappa << " wallE=" << E << " wallCmu=" << cmu
                << " kMin=" << coefficients.minimumK << " omegaMin=" << coefficients.minimumOmega
                << " b1=" << coefficients.b1 << " c1=" << coefficients.productionLimit << nl;
    }

    bool active() const {return distance_!=nullptr;}

    int upload(void* handle,label cells,label faces) const
    {
        const auto& mesh=k_.mesh();
        if (!distance_ || k_.size()!=cells || omega_.size()!=cells
            || distance_->size()!=cells || mesh.nFaces()!=faces)
            FatalErrorInFunction<<"SST fields and wall distance must use the resident mesh."
                << exit(FatalError);

        const scalar kMin=coefficients_.minimumK,omegaMin=coefficients_.minimumOmega;
        List<int> kMode(faces,0),omegaMode(faces,0);
        Field<double> kValues(faces,kMin),omegaValues(faces,omegaMin);
        forAll(mesh.boundaryMesh(),p)
        {
            const auto& patch=mesh.boundaryMesh()[p];
            const auto& omegaPatch=omega_.boundaryField()[p];
            if (isA<wallPolyPatch>(patch))
            {
                forAll(patch,i)
                {
                    const label face=patch.start()+i;
                    omegaMode[face]=1;
                    if (walls_.at(face)==ugkwp::gaswall::WallFamily::LowRe)
                    {
                        kMode[face]=1;
                        kValues[face]=0;
                        omegaValues[face]=max(omegaPatch[i],omegaMin);
                    }
                }
                continue;
            }
            const auto fill=[&](const fvPatchScalarField& field,const scalar lower,
                List<int>& mode,Field<double>& values)
            {
                const auto input=ugkp::boundary::foam::sstPatch(field);
                if (!input.mode) return;
                forAll(patch,i)
                {
                    const label face=patch.start()+i;
                    mode[face]=input.mode;
                    values[face]=max(input.values[i],lower);
                }
            };
            fill(k_.boundaryField()[p],kMin,kMode,kValues);
            fill(omegaPatch,omegaMin,omegaMode,omegaValues);
        }
        const GpuHostReadView<double> k(k_.primitiveField()),omega(omega_.primitiveField());
        const GpuHostReadView<double> distance(distance_->primitiveField());
        const ugkwp::SstConfiguration input
        {
            coefficients_,kMin,omegaMin,treatment_,kappa_,E_,cmu_,
            k.begin(),omega.begin(),distance.begin(),kMode.begin(),omegaMode.begin(),
            kValues.begin(),omegaValues.begin(),walls_.boundary.data(),walls_.ownerFace.data()
        };
        return ugkwpGpuResidentStrictConfigureSst(handle,&input);
    }
};
}
