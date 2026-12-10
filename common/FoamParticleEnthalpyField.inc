volScalarField rhoHp
(
    IOobject("rhoHp", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
    epsS*rhoS*dimensionedScalar("zeroParticleEnthalpy",dimensionSet(0,2,-2,0,0,0,0),scalar(0))
);
if (solveParticleTemperature)
{
    const ugkwp::ParticleCaloric law;
    forAll(Tp, cellI)
        rhoHp[cellI]=epsS[cellI]*rhoS.value()*law.enthalpy(Tp[cellI]);
}
