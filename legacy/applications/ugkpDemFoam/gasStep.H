{
    const double dt = runTime.deltaTValue();
    const scalarField& V = mesh.V();

    const volVectorField gradRho(fvc::grad(rho));
    riemann.residual
    (
        rho, U, p, gradRho, alphacf, alphac, gamma, rhoMin, rhoMin*Rgas*TMin,
        resM, resU, resE, sumA, phi
    );
    alphaRhoPhi = alphacf*phi;

    const volScalarField muEff("muEff", rho*(turbulence->nu() + turbulence->nut()));
    const surfaceScalarField muEfff(alphacf*fvc::interpolate(muEff));
    const volTensorField tauMC("tauMC", muEff*dev2(Foam::T(fvc::grad(U))));
    const surfaceVectorField tauF(mesh.Sf() & fvc::interpolate(tauMC));
    const volVectorField viscU(fvc::laplacian(muEfff, U) + fvc::div(alphacf*tauF));
    const surfaceScalarField sigmaDotU
    (
        (muEfff*mesh.magSf()*fvc::snGrad(U) + alphacf*tauF) & fvc::interpolate(U)
    );
    const volScalarField kappaEff
    (
        "kappaEff",
        thermo.kappa() + rho*thermo.Cp()*turbulence->nut()/Prt
    );
    const volScalarField viscE
    (
        fvc::div(sigmaDotU) + fvc::laplacian(alphacf*fvc::interpolate(kappaEff), T)
    );

    scalarField& rhoI = rho.primitiveFieldRef();
    vectorField& rhoUI = rhoU.primitiveFieldRef();
    scalarField& rhoEI = rhoE.primitiveFieldRef();
    const scalarField& aI = alphac.primitiveField();
    forAll(rhoI, c)
    {
        const double s = dt/(aI[c]*V[c]);
        rhoI[c] -= s*resM[c];
        rhoUI[c] += -s*resU[c] + dt*viscU[c]/aI[c];
        rhoEI[c] += -s*resE[c] + dt*viscE[c]/aI[c];
    }

    coPerDt = 0;
    forAll(sumA, c)
    {
        coPerDt = max(coPerDt, 0.5*sumA[c]/(aI[c]*V[c]));
    }
}
