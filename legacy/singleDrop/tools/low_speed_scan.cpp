#include <initializer_list>
#include <cstdio>
#include <cmath>
#include "wall/GpuFiniteWallContact.H"
#include "wall/GpuColdWallSolidification.H"
using namespace Foam::gpuThermal;
int main(){
  const ugkwp::ParticleMaterial pm{GpuReal(2803.7577)};
  for(double th: {145.0, 70.0}) for(double D: {0.000869, 0.005}){
    std::printf("theta %.0f D %.3f mm\n  V      We       beta   cap?  e_iso2\n", th, D*1e3);
    for(double V: {0.001,0.01,0.03,0.1,0.2,0.3,0.5,1.0,2.0}){
      const GpuReal c=std::cos(th*M_PI/180);
      auto imp=evaluateFiniteWallContactImpact(pm,GpuReal(2383.15),GpuReal(D),GpuReal(V),c,true);
      if (!imp.valid) return 1;
      std::printf("  %-6g %-8.4g %-6.3f %-5s %.4g\n",V,(double)imp.weber,(double)imp.betaMax,imp.sphericalCap?"yes":"no",
        (double)coldWallImpactReboundEnergy(imp.sphericalCap,imp.weber,imp.ohnesorge,imp.betaMax,c,GpuReal(coldWallCapEnergy(double(c)))));
    }}
}
