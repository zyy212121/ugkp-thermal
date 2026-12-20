// Host check of the implemented model with the worktree headers: e_iso^2 from coldWallImpactReboundEnergy
// (FiniteWallContactImpact outputs), pinning at the centre solid fraction e_iso^2 (advanceColdWallProfile with
// the threshold set to e_iso^2, as GpuColdWall1DPublish.inl does), release factor coldWallSolidifiedReboundFactor
// with phi = centre-ring solid mass / drop mass at the end of contact (as FiniteContactRelaxation.inl does).
// stdin: name D V Tp Twall rhoS thetaDeg wallRho wallCp wallK
#include <cstdio>
#include <cmath>
#include <algorithm>
#include "wall/GpuFiniteWallContact.H"
#include "wall/GpuColdWallSolidification.H"
using namespace Foam::gpuThermal;
int main()
{
    char name[64]; double D, V, Tp, Tw, rhoS, th, wr, wc, wk;
    std::printf("name,We,Oh,beta,e_iso2,deposit,pin_ms,beta_pin,phi_end,factor,e\n");
    while (std::scanf("%63s %lf %lf %lf %lf %lf %lf %lf %lf %lf", name, &D, &V, &Tp, &Tw, &rhoS, &th, &wr, &wc, &wk) == 10) {
        const ugkwp::ParticleMaterial particle{GpuReal(rhoS)};
        const GpuReal c = GpuReal(std::cos(th * M_PI / 180));
        const auto imp = evaluateFiniteWallContactImpact(particle, GpuReal(Tp), GpuReal(D), GpuReal(V), c, true);
        if (!imp.valid) { std::printf("%s,invalid\n", name); continue; }
        const GpuReal e2 = coldWallImpactReboundEnergy(imp.sphericalCap, imp.weber, imp.ohnesorge, imp.betaMax, c, GpuReal(coldWallCapEnergy(double(c))));
        const double mass = imp.physicalMassKg, vol = mass / rhoS, Amax = imp.maximumAreaM2, dur = imp.contactDurationS, pk = imp.peakTimeFraction;
        ColdWallSolidificationParameters p{GpuReal(2327), GpuReal(20), GpuReal(1.16e6), GpuReal(rhoS), GpuReal(1273), GpuReal(5.9), e2, GpuReal(0), 1, 4};
        GpuReal node[coldWallAxialNodeCount], ring[coldWallRadialRingCount];
        initialiseColdWallProfile(node, ring, GpuReal(Tp), p);
        GpuTime age = 0; GpuReal frozen = 0;
        const int N = 4000; const double dt = dur / N, eff = std::sqrt(wr * wc * wk);
        double pin = -1, bpin = 0;
        for (int n = 0; n < N; ++n) {
            const double mid = (n + 0.5) * dt;
            const double A = std::max(Amax * normalizedKinematicArea(GpuReal(mid / dur), GpuReal(pk), GpuReal(Amax), GpuReal(D), true), 1e-30);
            const auto st = advanceColdWallProfile(node, ring, age, frozen, p, GpuReal(vol), GpuReal(mass), GpuReal(Amax), GpuReal(A),
                                                   GpuTime(dur), GpuReal(pk), GpuTime(dt), GpuReal(Tw), GpuReal(eff), GpuReal(1), GpuReal(300), GpuReal(0));
            if (!st.valid) { std::printf("%s,step invalid at %d\n", name, n); return 1; }
            if (pin < 0 && frozen > 0) { pin = (n + 1) * dt; bpin = std::sqrt(frozen / (M_PI / 4 * D * D)); }
        }
        const double phi = ring[0] / mass;
        const bool deposit = coldWallContactDeposits(double(frozen),double(e2),phi);
        const double f = deposit ? 0 : coldWallSolidifiedReboundFactor(double(e2), phi);
        std::fprintf(stderr, "%s dur_ms %.4f Amax %.4e\n", name, dur * 1e3, Amax); std::printf("%s,%.3f,%.4f,%.3f,%.4f,%d,%.3f,%.3f,%.4f,%.3f,%.3f\n", name, (double)imp.weber, (double)imp.ohnesorge,
                    (double)imp.betaMax, (double)e2, deposit, pin < 0 ? -1.0 : pin * 1e3, bpin, phi, f, std::sqrt((double)e2) * f);
    }
}
