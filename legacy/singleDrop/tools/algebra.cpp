// Algebraic contact history straight from the solver headers (no re-implementation).
// usage: algebra <T K> <rho> <D m> <V m/s> <theta deg> <nSamples>
// prints: header line with beta_max, duration, peak fraction, We, Oh, then t_s,beta rows
// beta = sqrt(A/(pi/4 D^2)) where A = A_max * normalizedKinematicArea (coldWall1D path).
#include "wall/GpuFiniteWallContact.H"
#include <cstdio>
#include <cstdlib>
#include <cmath>

int main(int argc, char** argv)
{
    if (argc != 7) { std::fprintf(stderr, "usage\n"); return 2; }
    const double T = std::atof(argv[1]), rho = std::atof(argv[2]), D = std::atof(argv[3]);
    const double V = std::atof(argv[4]), th = std::atof(argv[5]);
    const int n = std::atoi(argv[6]);
    if (!(n > 0 && T > 0 && rho > 0 && D > 0 && V >= 0 && th > 0 && th < 180)) return 2;
    ugkwp::ParticleMaterial m{};
    m.density = GpuReal(rho);
    const double c = std::cos(th*3.14159265358979323846/180.0);
    const auto r = Foam::gpuThermal::evaluateFiniteWallContactImpact(m, GpuReal(T), GpuReal(D), GpuReal(V), GpuReal(c), true);
    if (!r.valid) { std::printf("invalid\n"); return 1; }
    std::printf("# betaMax %.9g duration %.9g peak %.9g We %.9g Oh %.9g\n",
        double(r.betaMax), double(r.contactDurationS), double(r.peakTimeFraction), double(r.weber), double(r.ohnesorge));
    const double A0 = 0.25*3.14159265358979323846*D*D;
    for (int i = 0; i <= n; ++i)
    {
        const double age = r.contactDurationS*i/n;
        const double a = double(Foam::gpuThermal::normalizedKinematicArea(
            GpuReal(age/r.contactDurationS), r.peakTimeFraction, r.maximumAreaM2, GpuReal(D), true));
        std::printf("%.9g,%.9g\n", age, std::sqrt(std::fmax(a*double(r.maximumAreaM2), 0.0)/A0));
    }
    return 0;
}
