#include "gasTransport/GasMechanismIO.H"
#include "gasTransport/MolecularTransportIO.H"
#include <stdexcept>
#include <iostream>
#include <string>

namespace {
using namespace ugkwp;
void require(bool ok) {
    if(!ok) throw std::runtime_error("unexpected species metadata");
}
template<class F> void rejects(F operation) {
    try { operation(); } catch (const std::runtime_error&) {return;}
    throw std::runtime_error("invalid species data was accepted");
}
std::string replace(std::string text,const std::string& before,const std::string& after) {
    return text.replace(text.find(before),before.size(),after);
}
template<int N> void exercise() {
    std::string names,data,d;
    for(int i=0;i<N;++i){
        const auto name="s"+std::to_string(i);
        names+=" "+name;
        data+=name+" { model linearCp; molarMass 0.028; minTemperature 1; maxTemperature 8000; "
            "coefficients ("+std::to_string(1100+i)+" 0 0); atoms (2); }\n";
        d+=" "+std::to_string(i+1)+"e-5";
    }
    auto text="gasMode mixtureFrozen; species ("+names+"); elements (X); speciesThermo { "+data
        +"} diffusion { model constant; coefficients ("+d+"); turbulentSchmidt 0.7; }";
    auto model=parseGasModelProperties(text);
    const auto thermo=model.template thermoView<N>();
    require(model.speciesNames.size()==N && thermo.speciesOrderHash);
    std::string mu,power;
    for(const auto& name:model.speciesNames) {
        mu+=name+" { muRef 1.72e-5; TRef 273; S 111; molarMass 0.028; } ";
        power+=name+" { DRef 1.2e-5; TRef 298; pRef 101325; temperatureExponent 1.5; pressureExponent -1; } ";
    }
    const auto input="viscosityModel sutherland; diffusivityModel powerLaw; species ("+names
        +"); sutherland { "+mu+" } powerLaw { "+power+" }";
    const auto transport=[&](const std::string& s){return parseMolecularTransport(s,model.speciesNames);};
    auto table=transport(input);
    validateTransportMolarMasses(table,model.species);
    require(table.hash&&table.massRatioQuarter.size()==N*N&&table.diffusion.size()==N);
    require(table.view().diffusion[N-1].pressureExponent==-1);
    for(int i=0;i<N*N;++i) require(table.massRatioQuarter[i]==1&&table.wilkeDenominator[i]==4);
    rejects([&]{validateTransportMolarMasses(transport(replace(input,"0.028","0.029")),model.species);});
    rejects([&]{transport(replace(input,"1.2e-5","-2e-5"));});
    if constexpr(N>1) rejects([&]{transport(replace(input,"s0 s1","s1 s0"));});
    const auto poly="viscosityModel const; conductivityModel massFractionPrandtl; species ("+names
        +"); massFractionPrandtl { species s0; coefficients (0.3 -1 1); }";
    require(transport(poly).coefficients.prandtlSpecies==0);
    rejects([&]{transport(replace(poly,"0.3","0.249"));});
    if constexpr(sizeof(GasTableReal)==4) {
        rejects([&]{transport(replace(poly,"0.3","0.2500000001"));});
        rejects([&]{transport(replace(input,"1.2e-5","1e-60"));});
        rejects([&]{transport(replace(input,"1.72e-5","1e60"));});
    } else {
        require(transport(replace(input,"1.2e-5","1e-60")).diffusion[0].DRef>0);
        require(transport(replace(poly,"0.3","0.2500000001")).coefficients.prandtlSpecies==0);
    }
    for(int i=0;i<N;++i) {
        require(model.speciesNames[i]=="s"+std::to_string(i));
        require(thermo.coefficients[thermo.species[i].coefficientOffset]==1100+i);
    }
    rejects([&]{model.template thermoView<N+1>();});
    if constexpr(N>1) rejects([&]{model.template thermoView<N-1>();});
    for(auto bad: {replace(text,names,names+" s0"),replace(text,"1100 0 0","1100 0 0 0"),
                   replace(text,"atoms (2)","atoms (2 0)"),replace(text,d,d+" 0"),
                   replace(text,d," -1"+d.substr(d.find(' ',1)==std::string::npos?d.size():d.find(' ',1))),
                   replace(text,d,"0 nan"),replace(text,"0.7;","0;")})
        rejects([&]{parseGasModelProperties(bad);});
    std::cout<<" N="<<N<<" hash="<<thermo.speciesOrderHash;
    if constexpr(N==3) {
        std::string mech=R"(phase gas; species (s2 s0 s1);
            referencePressure 101325; independentRank 1; stoichiometricBasis (-1 0 1);
            reactions { reaction0 {
                type thirdBody; reversible false; highRate (1 0 0);
                defaultEfficiency 1; efficiencies (1 2.0); reactants (0 1); products (2 1);
            } })";
        auto parse=[&](const std::string& rule){
            return parseGasMechanismProperties<N>(rule,thermo,"gas",model.speciesNames);
        };
        const auto ordered=parse(mech);
        require(ordered.speciesNames==model.speciesNames && ordered.speciesOrderHash==thermo.speciesOrderHash);
        require(ordered.reactants[0].species==2 && ordered.products[0].species==1
            && ordered.efficiencies[0].species==0);
        require(ordered.stoichiometricBasis==std::vector<GasTableReal>({0,1,-1}));
        for(auto bad: {replace(mech,"s2","s0"),replace(mech,"s2","s3"),replace(mech,"gas","other"),
                       replace(mech,"-1 0 1","-1 0 1 0"),replace(mech,"s2 s0","s0"),
                       replace(mech,"2 1);","3 1);"),replace(mech,"1 0 0","1 0 0 1")})
            rejects([&]{parse(bad);});
    }
}
}
int main() {
    exercise<1>();exercise<2>();exercise<3>();exercise<5>();
    std::cout<<" species input OK\n";
}
