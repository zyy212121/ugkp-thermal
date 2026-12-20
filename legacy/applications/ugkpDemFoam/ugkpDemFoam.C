#include "GpuPrecisionTypes.H"
#include "GpuDragAlgebra.cuh"
#include "RiemannGasFlux.cuh"
#include "fvCFD.H"
#include "psiThermo.H"
#include "phaseCompressibleMomentumTransportModel.H"
#include "HardSphereCloud.H"
#include "GasRiemann.H"
#include <omp.h>

int main(int argc, char *argv[])
{
    #include "setRootCase.H"
    #include "createTime.H"
    #include "createMesh.H"
    #include "createFields.H"

    turbulence->validate();

    const scalar Rgas = (thermo.Cp() - thermo.Cv())().primitiveField()[0];
    const scalar gamma = (thermo.Cp()/thermo.Cv())().primitiveField()[0];

    GasRiemann riemann(mesh);
    scalarField resM(mesh.nCells()), resE(mesh.nCells()), sumA(mesh.nCells());
    vectorField resU(mesh.nCells());
    scalar coPerDt = 0;

    {
        const volVectorField gradRho(fvc::grad(rho));
        riemann.residual
        (
            rho, U, p, gradRho, alphacf, alphac, gamma, rhoMin, rhoMin*Rgas*TMin,
            resM, resU, resE, sumA, phi
        );
        forAll(sumA, c)
        {
            coPerDt = max(coPerDt, 0.5*sumA[c]/(alphac[c]*mesh.V()[c]));
        }
        runTime.setDeltaT(min(maxCo/coPerDt, maxDeltaT));
    }

    Info<< "gamma " << gamma << " R " << Rgas << " threads " << omp_get_max_threads()
        << " particles " << cloud.size() << " dt0 " << runTime.deltaTValue() << nl << endl;

    scalarField alphaOld(alphac.primitiveField());
    vectorField curl(mesh.nCells(), Zero);
    const double wall0 = omp_get_wtime();
    double gasSeconds = 0, turbSeconds = 0, poreSeconds = 0;
    label step = 0;

    while (runTime.run())
    {
        if (step > 0 && step % courantUpdateInterval == 0)
        {
            const scalar target = min(maxCo/coPerDt, maxDeltaT);
            runTime.setDeltaT(min(target, maxGrowth*runTime.deltaTValue()));
        }
        runTime++;
        ++step;
        const double dt = runTime.deltaTValue();

        double t0 = omp_get_wtime();
        #include "gasStep.H"
        #include "recoverPrimitives.H"
        gasSeconds += omp_get_wtime() - t0;

        if (solveParticles)
        {
            curl = fvc::curl(U)().primitiveField();
            const scalarField muI(thermo.mu()().primitiveField());
            cloud.exchange
            (
                dt, rho.primitiveField(), U.primitiveField(), muI,
                turbulence->k()().primitiveField(), turbulence->omega()().primitiveField(),
                curl, alphac.primitiveField(), rhoU.primitiveFieldRef(), rhoE.primitiveFieldRef()
            );
            t0 = omp_get_wtime();
            #include "recoverPrimitives.H"
            poreSeconds += omp_get_wtime() - t0;

            cloud.collide(dt);
            cloud.inject(dt, U);
            if (sortInterval > 0 && step % sortInterval == 0) cloud.sortByCell();

            t0 = omp_get_wtime();
            alphaOld = alphac.primitiveField();
            cloud.solidFraction(epsilonS.primitiveFieldRef());
            alphac.primitiveFieldRef() = max(1.0 - epsilonS.primitiveField(), alphacMin);
            alphac.correctBoundaryConditions();
            alphacf = fvc::interpolate(alphac);
            {
                scalarField& rhoI = rho.primitiveFieldRef();
                vectorField& rhoUI = rhoU.primitiveFieldRef();
                scalarField& rhoEI = rhoE.primitiveFieldRef();
                const scalarField& aN = alphac.primitiveField();
                forAll(aN, c)
                {
                    const scalar a0 = alphaOld[c], a1 = aN[c];
                    if (a0 == a1) continue;
                    const scalar gain = a0/a1;
                    rhoEI[c] = (a0*rhoEI[c] - p[c]*(a1 - a0))/a1;
                    rhoI[c] *= gain;
                    rhoUI[c] *= gain;
                }
            }
            #include "recoverPrimitives.H"
            poreSeconds += omp_get_wtime() - t0;
        }

        t0 = omp_get_wtime();
        alphaRhoPhi = alphacf*phi;
        turbulence->correct();
        turbSeconds += omp_get_wtime() - t0;

        if (step % logInterval == 0 || !runTime.run())
        {
            double mp = 0, kp = 0;
            vector pp = Zero;
            cloud.particleTotals(mp, pp, kp);
            const scalarField& V = mesh.V();
            const scalarField& aI = alphac.primitiveField();
            double mg = 0, eg = 0;
            vector pg = Zero;
            forAll(V, c)
            {
                const double w = aI[c]*V[c];
                mg += w*rho[c];
                pg += w*rhoU[c];
                eg += w*rhoE[c];
            }
            const HardSphereCloud::StepCounters& n = cloud.counters();
            HardSphereCloud::PhaseSeconds& s = cloud.seconds();
            Info<< "UGKP_DEM_STEP step=" << step
                << " time=" << runTime.value()
                << " dt=" << dt
                << " Co=" << coPerDt*dt
                << " parcels=" << cloud.size()
                << " collisions=" << n.collisions
                << " wallHits=" << n.wallHits
                << " escaped=" << n.escaped
                << " injected=" << n.injected
                << " lost=" << n.lost
                << " events=" << n.events
                << " rebuilds=" << n.rebuilds
                << " crossings=" << n.crossings
                << " stale=" << n.stale
                << " maxNeighbours=" << n.maxNeighbours
                << " maxEpsS=" << gMax(epsilonS.primitiveField())
                << " gasMass=" << mg << " gasMom=" << pg << " gasEnergy=" << eg
                << " solidMass=" << mp << " solidMom=" << pp << " solidKE=" << kp
                << " secGas=" << gasSeconds
                << " secExchange=" << s.exchange
                << " secCollide=" << s.collide
                << " secPredict=" << s.predict
                << " secEvents=" << s.events
                << " secInject=" << s.inject
                << " secFraction=" << s.fraction
                << " secPore=" << poreSeconds
                << " secTurb=" << turbSeconds
                << " wall=" << omp_get_wtime() - wall0
                << endl;
            cloud.resetCounters();
        }

        if (runTime.writeTime())
        {
            runTime.write();
            mkDir(runTime.timePath());
            cloud.sortByCell();
            cloud.write(runTime.timePath()/"demParticles.dat");
        }
    }

    Info<< "UGKP_DEM_END steps=" << step << " wall=" << omp_get_wtime() - wall0 << nl << endl;

    return 0;
}
