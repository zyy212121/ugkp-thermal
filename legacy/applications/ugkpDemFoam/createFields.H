Info<< "Reading thermophysical properties\n" << endl;

autoPtr<psiThermo> pThermo(psiThermo::New(mesh));
psiThermo& thermo = pThermo();

volScalarField& e = thermo.he();
volScalarField& p = thermo.p();
const volScalarField& T = thermo.T();
const volScalarField& psi = thermo.psi();

volVectorField U
(
    IOobject("U", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volScalarField rho
(
    IOobject("rho", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    thermo.rho()
);

volVectorField rhoU
(
    IOobject("rhoU", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
    rho*U
);

volScalarField rhoE
(
    IOobject("rhoE", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::NO_WRITE),
    rho*(e + 0.5*magSqr(U))
);

surfaceScalarField phi("phi", fvc::flux(rhoU));

volScalarField alphac
(
    IOobject("alphac", runTime.timeName(), mesh, IOobject::MUST_READ, IOobject::AUTO_WRITE),
    mesh
);

volScalarField epsilonS
(
    IOobject("epsilonS", runTime.timeName(), mesh, IOobject::NO_READ, IOobject::AUTO_WRITE),
    mesh,
    dimensionedScalar(dimless, 0)
);

const dictionary& couplingDict = mesh.solution().dict().subDict("coupling");
const scalar alphacMin = couplingDict.lookup<scalar>("alphacMin");
const scalar Prt = couplingDict.lookup<scalar>("Prt");
const scalar rhoMin = couplingDict.lookup<scalar>("rhoMin");
const scalar TMin = couplingDict.lookup<scalar>("TMin");
const scalar maxCo = couplingDict.lookup<scalar>("maxCo");
const scalar maxDeltaT = couplingDict.lookup<scalar>("maxDeltaT");
const scalar maxGrowth = couplingDict.lookup<scalar>("maximumTimeStepGrowth");
const label courantUpdateInterval = couplingDict.lookup<label>("courantUpdateInterval");
const label logInterval = couplingDict.lookup<label>("logInterval");
const label sortInterval = couplingDict.lookup<label>("sortInterval");
const bool solveParticles = couplingDict.lookup<bool>("solveParticles");
const bool thermalizeTheta = couplingDict.lookup<bool>("thermalizeTheta");

IOdictionary particleDict
(
    IOobject("demProperties", runTime.constant(), mesh, IOobject::MUST_READ, IOobject::NO_WRITE)
);

HardSphereCloud cloud(mesh, particleDict);

{
    const fileName own = runTime.timePath()/"demParticles.dat";
    const fileName ugkp = runTime.timePath()/"gpuResidentStrictParticles.dat";
    if (isFile(own))
    {
        cloud.readOwn(own);
    }
    else if (isFile(ugkp))
    {
        cloud.readUgkp(ugkp, runTime.timePath()/"gpuResidentStrictSourceResidual.dat", thermalizeTheta);
    }
}

if (solveParticles)
{
    cloud.sortByCell();
    cloud.solidFraction(epsilonS.primitiveFieldRef());
    alphac.primitiveFieldRef() = max(1.0 - epsilonS.primitiveField(), alphacMin);
}
alphac.correctBoundaryConditions();
epsilonS.correctBoundaryConditions();

surfaceScalarField alphacf("alphacf", fvc::interpolate(alphac));
surfaceScalarField alphaRhoPhi("alphaRhoPhi", alphacf*phi);

autoPtr<phaseCompressible::momentumTransportModel> turbulence
(
    phaseCompressible::momentumTransportModel::New(alphac, rho, U, alphaRhoPhi, phi, thermo)
);
