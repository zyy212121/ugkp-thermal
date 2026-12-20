#include "FoamParticleMaterial.H"
#include "gasBoundary/FoamInletValidation.H"
#pragma once
#include "FoamGasNumericsControls.H"
#include "FoamSolverScheme.H"
#include "FoamGasTimeStepControls.H"
#include "FoamMomentumTransportInput.H"
#include "FoamParticleSolverControls.H"
#include "gasNumerics/FoamGasScalarSolverControls.H"
#include <type_traits>
#include "FoamParticleDiameterDistribution.H"
#include "fvCFD.H"
#include "physicoChemicalConstants.H"
#include "zeroGradientFvPatchFields.H"
#include "wallDist.H"
#include "uniformDimensionedFields.H"
#include "gasTransport/GasNumericsIO.H"
#include "ProgressLogging.H"
#include "FoamGasOutput.H"

#ifndef UGKWP_USE_CUDA
#error gasUGKP must be built with UGKWP_USE_CUDA; use private_backend/build_private_backend.sh
#endif

#ifdef UGKWP_USE_CUDA
#include "../gasUGKP/gpu/GpuResidentStrict.H"
#include "gpu/GpuBoundarySchedule.H"
#include "../gasUGKP/gpu/GpuDragModel.H"
#include "autoPtr.H"
#endif

using namespace Foam;


namespace
{
inline bool finiteScalar(const scalar x)
{
    return std::isfinite(x);
}
}
