using GasSolverReal=typename std::conditional<ugkp::precision::compiledBits==32,float,double>::type;
const auto startupValue=[](const auto& field,label i,label patch) {
    return patch<0?field[i]:field.boundaryField()[patch][i];
};
const auto startupSpeedSquared=[](const vector& v) {
    const GasSolverReal x=GasSolverReal(v.x()),y=GasSolverReal(v.y()),z=GasSolverReal(v.z());return x*x+y*y+z*z;
};
const auto startupScalar=[&](const word& name,const dimensionSet& dimensions,auto evaluate) {
    auto result=volScalarField::New(name,mesh,dimensions);auto& field=result.ref();
    forAll(field,i)field[i]=scalar(evaluate(i,label(-1)));
    forAll(field.boundaryField(),patch)
        forAll(field.boundaryField()[patch],i)field.boundaryFieldRef()[patch][i]=scalar(evaluate(i,patch));
    return result;
};
const auto startupVector=[&](const word& name,const dimensionSet& dimensions,auto evaluate) {
    auto result=volVectorField::New(name,mesh,dimensions);auto& field=result.ref();
    forAll(field,i)field[i]=evaluate(i,label(-1));
    forAll(field.boundaryField(),patch)
        forAll(field.boundaryField()[patch],i)field.boundaryFieldRef()[patch][i]=evaluate(i,patch);
    return result;
};

volVectorField rhoU
(
    IOobject("rhoU", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
    startupVector("gasInitialRhoU",rho.dimensions()*U.dimensions(),[&](label i,label patch) {
        const GasSolverReal mass=GasSolverReal(startupValue(rho,i,patch));const auto u=startupValue(U,i,patch);
        return vector(mass*GasSolverReal(u.x()),mass*GasSolverReal(u.y()),mass*GasSolverReal(u.z()));
    })
);

volScalarField rhoE
(
    IOobject("rhoE", runTime.timeName(), mesh, IOobject::READ_IF_PRESENT, IOobject::AUTO_WRITE),
    startupScalar("gasInitialRhoE",p.dimensions(),[&](label i,label patch) {
        return GasSolverReal(startupValue(p,i,patch))/(GasSolverReal(gammaG.value())-GasSolverReal(1))
            +GasSolverReal(startupValue(rho,i,patch))*GasSolverReal(.5)*startupSpeedSquared(startupValue(U,i,patch));
    })
);

sharedGasModel.initialiseFields(runTime, mesh, rho, rhoU, rhoE, U, p, Tgas);
