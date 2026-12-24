#pragma once
#include "FoamInput.H"

namespace ugkp { namespace boundary { namespace foam {

inline void validateZeroParticleFraction(const volScalarField& eps, bool steadyGas)
{
    const char* rule=steadyGas
        ? "gasUGKPSteady is gas-only. Use gasUGKP for particle input. Expected zero"
        : "gpuResidentPureGasOnly requires zero";
    const scalar threshold=steadyGas ? scalar(0) : scalar(SMALL);
    for (const auto value : eps.primitiveField())
        if (!(mag(value)<=threshold))
            FatalErrorInFunction << rule << " initial epsilonS in "
                << eps.objectPath() << exit(FatalError);

    forAll(eps.boundaryField(),patch)
    {
        const auto& field=eps.boundaryField()[patch];
        const auto& pp=field.patch().patch();
        if (pp.coupled() || isA<wallPolyPatch>(pp) || isA<emptyPolyPatch>(pp)
            || isA<wedgePolyPatch>(pp) || isA<symmetryPolyPatch>(pp) || isA<symmetryPlanePolyPatch>(pp))
            continue;

        const auto requireZero=[&](scalar value,const char* entry,label index)
        {
            if (value!=0)
                FatalErrorInFunction << rule << " epsilonS on patch "
                    << pp.name() << " in " << eps.objectPath() << ". " << entry << "[" << index
                    << "] = " << value << ". Set the inlet and all table values to zero."
                    << exit(FatalError);
        };
        if (field.fixesValue())
            forAll(field,i) requireZero(field[i],"value",i);
        if (isA<inletOutletFvPatchField<scalar>>(field))
        {
            const auto& inlet=refCast<const inletOutletFvPatchField<scalar>>(field).refValue();
            forAll(inlet,i) requireZero(inlet[i],"inletValue",i);
        }
        if (field.type()!="uniformFixedValue") continue;

        try
        {
            const dictionary config=configuration(field);
            Definition program;
            const int index=appendFunction<scalar>(program,config,"uniformValue");
            if (index<0) throw std::runtime_error("missing uniformValue");
            validate(program);
            const auto& fn=program.functions[index];
            requireZero(fn.constant,"uniformValue",0);
            for (int i=0;i<fn.count;++i)
                requireZero(epsilonTermAmplitude(fn.kind,program.terms[fn.begin+i]),
                    fn.kind==FunctionKind::Table ? "table value" : "polynomial coefficient",i);
        }
        catch (const std::exception& failure)
        {
            FatalErrorInFunction << rule << " epsilonS. Cannot verify patch "
                << pp.name() << " in " << eps.objectPath() << ". " << failure.what()
                << ". Use fixedValue with value uniform 0." << exit(FatalError);
        }
    }
}

inline void validateParticleInletInput
(
    const dictionary& properties,
    const volScalarField& eps,
    const bool pureGas
)
{
    string ignored;
    for (const char* key : {"gpuResidentInletPatch","gpuResidentPressureTable",
                            "gpuResidentVolumeFractionTable","gpuResidentInletTemperature"})
        if (properties.found(key)) ignored+=" "+string(key);
    if (!ignored.empty())
    {
        WarningInFunction << "Ignored legacy particleProperties entries" << ignored.c_str()
            << ". Use epsilonS for the particle volume fraction and the gas fields for gas inlet data." << nl;
    }
    if (pureGas) validateZeroParticleFraction(eps,false);
}

}}}
