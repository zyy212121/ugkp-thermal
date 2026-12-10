#pragma once
#include "operators/ParticleExchangeModel.H"
#include "GpuPrecisionTypes.H"
#include "autoPtr.H"
#include "dictionary.H"
#include "error.H"
#include "scalar.H"
#include "word.H"

namespace Foam
{
class GpuDragModel
{
    word name_;
    label id_;
    scalar residual_;
    GpuDragModel(const word& name,label id,scalar residual)
    : name_(name),id_(id),residual_(residual) {}
public:
    label modelId() const {return id_;}
    const word& modelName() const {return name_;}
    scalar residualRe() const {return residual_;}
    static autoPtr<GpuDragModel> New(const dictionary& dict)
    {
        const word name=dict.lookupOrDefault<word>("dragModel","SchillerNaumann");
        const int id=ugkp::exchange::dragModelId(name);
        if (id<0) FatalErrorInFunction<<"Unsupported dragModel "<<name<<exit(FatalError);
        scalar residual=1e-3;
        if (id==ugkp::exchange::gidaspow)
        {
            const auto coeffs=dict.subOrEmptyDict("GidaspowErgunWenYuCoeffs");
            if (dict.found("dragResidualRe") && coeffs.found("residualRe"))
                FatalErrorInFunction<<"Specify residualRe only once in GidaspowErgunWenYuCoeffs"<<exit(FatalError);
            residual=dict.found("dragResidualRe")?readScalar(dict.lookup("dragResidualRe"))
                :coeffs.lookupOrDefault<scalar>("residualRe",1e-3);
            if (!(residual>=GPU_REAL_MIN && residual<=GPU_REAL_MAX))
                FatalErrorInFunction<<"GidaspowErgunWenYu residualRe must be finite, positive and normal at solver precision"
                    <<exit(FatalError);
        }
        return autoPtr<GpuDragModel>(new GpuDragModel(name,id,residual));
    }
};
}
