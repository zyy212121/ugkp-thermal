#pragma once
#include "GasModelIO.H"
#include <algorithm>
#include "MolecularViscosity.H"
namespace ugkwp {


template<class Real> struct MolecularTransportConfigurationStorage {
    MolecularViscosityModel model=MolecularViscosityModel::Constant;
    std::vector<std::string> speciesNames;
    std::vector<SutherlandSpecies<Real>> species;
    std::vector<Real> massRatioQuarter,wilkeDenominator;
    MolecularViscosityView<Real> coefficients;
    std::vector<PowerLawDiffusivity<Real>> diffusion;
    std::uint64_t hash=0;
    MolecularViscosityView<Real> view() const {
        auto v=coefficients;v.model=model;v.count=int(speciesNames.empty()?species.size():speciesNames.size());
        v.species=species.data();v.massRatioQuarter=massRatioQuarter.data();v.wilkeDenominator=wilkeDenominator.data();
        v.diffusion=diffusion.empty()?nullptr:diffusion.data();v.diffusionCount=int(diffusion.size());return v;
    }
};
using MolecularTransportConfiguration = MolecularTransportConfigurationStorage<GasTableReal>;

// Check the original coefficients and the values the kernels will actually
// see. A positive diffusion coefficient must never turn into zero on upload.
template<class R>
inline void validateTransportPolynomial(const R* a,const char* name,bool zeroAllowed)
{
    const auto check=[&](R value) {
        if(!gasFinite(value) || (zeroAllowed?value<R(0):value<=R(0)))
            throw std::runtime_error(std::string(name)+": invalid over mass fractions [0,1]");
    };
    check(a[0]);check(transportPolynomial(a,R(1)));
    if(a[2]!=R(0)) {
        const R x=-R(.5)*a[1]/a[2];
        if(x>R(0)&&x<R(1))check(transportPolynomial(a,x));
    }
}

template<class D, class S>
inline MolecularTransportConfigurationStorage<D> castMolecularTransportConfiguration
(const MolecularTransportConfigurationStorage<S>& input)
{
    MolecularTransportConfigurationStorage<D> out;
    const auto representable=[](S x) {
        if(!std::isfinite(x) || std::abs(x)>std::numeric_limits<D>::max()
           || (x!=S(0) && D(x)==D(0)))
            throw std::runtime_error("gasTransportProperties: value outside storage precision");
    };
    for(const auto& a:input.species) {
        representable(a.muRef);representable(a.TRef);representable(a.S);representable(a.molarMass);
    }
    for(const auto& a:input.diffusion) {
        representable(a.DRef);representable(a.TRef);representable(a.pRef);
        representable(a.temperatureExponent);representable(a.pressureExponent);
    }
    representable(input.coefficients.compositionTRef);
    for(S x:input.coefficients.muCoefficients)representable(x);
    for(S x:input.coefficients.sCoefficients)representable(x);
    for(S x:input.coefficients.prandtlCoefficients)representable(x);
    out.model=input.model;
    out.speciesNames=input.speciesNames;
    out.species=castGasModelTable<SutherlandSpecies<D>>(input.species);
    out.coefficients=castMolecularViscosityMetadata<D>(input.coefficients);
    out.diffusion=castGasModelTable<PowerLawDiffusivity<D>>(input.diffusion);
    out.hash=input.hash;
    if(out.model==MolecularViscosityModel::MassFractionSutherland) {
        validateTransportPolynomial(out.coefficients.muCoefficients,"muRef",false);
        validateTransportPolynomial(out.coefficients.sCoefficients,"S",true);
    }
    if(out.coefficients.prandtlSpecies>=0)
        validateTransportPolynomial(out.coefficients.prandtlCoefficients,"Pr",false);
    const auto pairs=out.species.size()*out.species.size();
    out.massRatioQuarter.reserve(pairs);out.wilkeDenominator.reserve(pairs);


    for (const auto& a : out.species) for (const auto& b : out.species)
    {
        const D quarter=std::sqrt(std::sqrt(b.molarMass/a.molarMass));
        const D denominator=std::sqrt(D(8)*(D(1)+a.molarMass/b.molarMass));
        if(!(quarter>D(0))||!gasFinite(quarter)||!gasFinite(denominator))
            throw std::runtime_error("gasTransportProperties: unrepresentable Wilke factors");
        out.massRatioQuarter.push_back(quarter);
        out.wilkeDenominator.push_back(denominator);
    }
    return out;
}

inline MolecularTransportConfiguration parseMolecularTransport(const std::string& text,
    const std::vector<std::string>& expected={}) {
    using namespace gasModelIoDetail;

    MolecularTransportConfigurationStorage<double> out;if(text.empty())return castMolecularTransportConfiguration<GasTableReal>(out);
    Tokens tokens(text);const auto dict=tokens.dictionary();
    const auto tag=word(dict,"viscosityModel");
    const auto optionalWord=[&](const char* key,const char* fallback){return dict.find(key)==dict.end()?std::string(fallback):word(dict,key);};
    const auto pr=optionalWord("conductivityModel","constantPrandtl");
    const auto dm=optionalWord("diffusivityModel","const");
    if(tag=="const"&&pr=="constantPrandtl"&&dm=="const")return castMolecularTransportConfiguration<GasTableReal>(out);
    if(tag!="const"&&tag!="sutherland"&&tag!="massFractionSutherland")throw std::runtime_error("unknown viscosityModel: "+tag);
    if(pr!="constantPrandtl"&&pr!="massFractionPrandtl")throw std::runtime_error("unknown conductivityModel: "+pr);
    if(dm!="const"&&dm!="powerLaw")throw std::runtime_error("unknown diffusivityModel: "+dm);
    if(expected.empty()&&(tag=="massFractionSutherland"||pr=="massFractionPrandtl"||dm=="powerLaw"))
        throw std::runtime_error("composition and species diffusion models require an active transported mixture");
    out.speciesNames=list(dict,"species");
    if(out.speciesNames.empty()||(!expected.empty()&&out.speciesNames!=expected)
        ||(expected.empty()&&out.speciesNames.size()!=1))
        throw std::runtime_error("gasTransportProperties: species must match the transported species order, or contain one legacy gas");
    if(tag=="sutherland"){
    out.model=MolecularViscosityModel::SutherlandWilke;
    const auto& entries=subdict(dict,"sutherland");
    out.hash=speciesIdentity(out.speciesNames);hashWord(out.hash,"sutherland-wilke-v1");
    for(const auto& name:out.speciesNames){
        const auto& data=subdict(entries,name);SutherlandSpecies<double> s;
        s.muRef=scalar(data,"muRef");s.TRef=scalar(data,"TRef");s.S=scalar(data,"S");s.molarMass=scalar(data,"molarMass");
        if(!gasFinite(s.muRef)||!(s.muRef>0)||!gasFinite(s.TRef)||!(s.TRef>0)
            ||!gasFinite(s.S)||s.S<0||!gasFinite(s.molarMass)||!(s.molarMass>0))
            throw std::runtime_error("gasTransportProperties: require finite muRef,TRef,molarMass > 0 and S >= 0 for "+name);
        out.species.push_back(s);hashScalar(out.hash,s.muRef);hashScalar(out.hash,s.TRef);
        hashScalar(out.hash,s.S);hashScalar(out.hash,s.molarMass);
    }
    }
    const auto selected=[&](const auto& data){const auto name=word(data,"species");
        const auto it=std::find(out.speciesNames.begin(),out.speciesNames.end(),name);
        if(it==out.speciesNames.end())throw std::runtime_error("transport composition species not transported: "+name);
        return int(it-out.speciesNames.begin());};
    const auto polynomial=[&](const auto& data,const char* name,double* a){
        const auto values=list(data,name);if(values.empty()||values.size()>3)throw std::runtime_error(std::string(name)+": require 1 to 3 ascending polynomial coefficients");
        for(std::size_t i=0;i<values.size();++i){std::size_t used=0;a[i]=std::stod(values[i],&used);if(used!=values[i].size()||!gasFinite(a[i]))throw std::runtime_error(std::string(name)+": nonfinite or invalid coefficient");}
    };
    if(tag=="massFractionSutherland"||pr!="constantPrandtl"||dm!="const"){
        if(!out.hash)out.hash=speciesIdentity(out.speciesNames);
        hashWord(out.hash,"local-molecular-transport-v1");hashWord(out.hash,tag);hashWord(out.hash,pr);hashWord(out.hash,dm);
    }
    if(tag=="massFractionSutherland"){
        const auto& d=subdict(dict,"massFractionSutherland");auto& v=out.coefficients;
        out.model=MolecularViscosityModel::MassFractionSutherland;v.compositionSpecies=selected(d);v.compositionTRef=scalar(d,"TRef");
        if(!gasFinite(v.compositionTRef)||v.compositionTRef<=0)throw std::runtime_error("massFractionSutherland: TRef must be positive");
        polynomial(d,"muRefCoefficients",v.muCoefficients);polynomial(d,"SCoefficients",v.sCoefficients);
        validateTransportPolynomial(v.muCoefficients,"muRef",false);validateTransportPolynomial(v.sCoefficients,"S",true);
        hashWord(out.hash,out.speciesNames[v.compositionSpecies]);hashScalar(out.hash,v.compositionTRef);
        for(double a:v.muCoefficients)hashScalar(out.hash,a);
        for(double a:v.sCoefficients)hashScalar(out.hash,a);
    }
    if(pr=="massFractionPrandtl"){
        const auto& d=subdict(dict,"massFractionPrandtl");auto& v=out.coefficients;v.prandtlSpecies=selected(d);
        polynomial(d,"coefficients",v.prandtlCoefficients);validateTransportPolynomial(v.prandtlCoefficients,"Pr",false);
        hashWord(out.hash,out.speciesNames[v.prandtlSpecies]);for(double a:v.prandtlCoefficients)hashScalar(out.hash,a);
    }
    if(dm=="powerLaw")for(const auto& name:out.speciesNames){
        const auto& d=subdict(subdict(dict,"powerLaw"),name);PowerLawDiffusivity<double> a;
        a.DRef=scalar(d,"DRef");a.TRef=scalar(d,"TRef");a.pRef=scalar(d,"pRef");a.temperatureExponent=scalar(d,"temperatureExponent");a.pressureExponent=scalar(d,"pressureExponent");
        const double values[]={a.DRef,a.TRef,a.pRef,a.temperatureExponent,a.pressureExponent};
        for(double x:values){if(!gasFinite(x))throw std::runtime_error("powerLaw: require finite coefficients");hashScalar(out.hash,x);}
        if(a.DRef<0||a.TRef<=0||a.pRef<=0)throw std::runtime_error("powerLaw: DRef >= 0, TRef and pRef > 0 required");
        out.diffusion.push_back(a);
    }
    return castMolecularTransportConfiguration<GasTableReal>(out);
}
template<class Species> inline void validateTransportMolarMasses(const MolecularTransportConfiguration& transport,
    const std::vector<Species>& species) {
    if(transport.model!=MolecularViscosityModel::SutherlandWilke)return;
    if(transport.species.size()!=species.size())
        throw std::runtime_error("molecular transport and thermodynamic species counts differ");
    for(std::size_t i=0;i<species.size();++i)
        if(std::abs(transport.species[i].molarMass-GasTableReal(species[i].molarMass))
            >GasTableReal(1e-12)*GasTableReal(species[i].molarMass))
            throw std::runtime_error("gasTransportProperties: molarMass differs from gas calorics for "+transport.speciesNames[i]);
}
inline MolecularTransportConfiguration readMolecularTransport(const std::string& path,
    const std::vector<std::string>& species={}) {
    std::ifstream input(path);
    if(!input){struct stat info;if(::stat(path.c_str(),&info)!=0&&errno==ENOENT)return {};
        throw std::runtime_error("cannot read molecular transport: "+path);}
    const std::string text((std::istreambuf_iterator<char>(input)),{});
    if(input.bad())throw std::runtime_error("failed reading molecular transport: "+path);
    return parseMolecularTransport(text,species);
}
}
