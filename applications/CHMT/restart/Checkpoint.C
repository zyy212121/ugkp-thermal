#include "../../../common/gasBoundary/Wire.H"
#include "Checkpoint.H"
#include "CheckpointFields.H"
#include "../../../common/GpuParticleRestartConversion.H"
#include "../../../common/PrecisionRestart.H"
#include "../../../common/ParticleRestartIO.H"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>
namespace chmt { namespace {
using Bytes=std::vector<unsigned char>;
std::uint64_t checksum(const unsigned char* p,std::size_t n,std::uint64_t h=14695981039346656037ULL){for(std::size_t i=0;i<n;++i){h^=p[i];h*=1099511628211ULL;}return h;}
struct Encoder;struct Decoder;
template<class Archive,class Scalar> void visit(Archive&, Vector3<Scalar>&);
template<class Archive,class Scalar> void visit(Archive&, const Vector3<Scalar>&);
template<class Archive> void visit(Archive&, GasQ&);
template<class Archive> void visit(Archive&, const GasQ&);
template<class Archive> void visit(Archive&, ugkwp::ChemistryAudit<PhysicalReal,Ns>&);
template<class Archive> void visit(Archive&, const ugkwp::ChemistryAudit<PhysicalReal,Ns>&);
template<class Archive> void visit(Archive&, GasPrimitive&);
template<class Archive> void visit(Archive&, const GasPrimitive&);
template<class Archive> void visit(Archive&, SolidQ&);
template<class Archive> void visit(Archive&, const SolidQ&);
template<class Archive> void visit(Archive&, SurfaceFront&);
template<class Archive> void visit(Archive&, const SurfaceFront&);
template<class Archive> void visit(Archive&, ParticleQ&);
template<class Archive> void visit(Archive&, const ParticleQ&);
template<class Archive> void visit(Archive&, SstQ&);
template<class Archive> void visit(Archive&, const SstQ&);
template<class Archive> void visit(Archive&, SstPrimitive&);
template<class Archive> void visit(Archive&, const SstPrimitive&);
template<class Archive> void visit(Archive&, SpeciesThermo&);
template<class Archive> void visit(Archive&, const SpeciesThermo&);
template<class Archive> void visit(Archive&, GasSstIntegralAudit&);
template<class Archive> void visit(Archive&, const GasSstIntegralAudit&);
template<class Archive> void visit(Archive&, CondensedThermo&);
template<class Archive> void visit(Archive&, const CondensedThermo&);
template<class Archive> void visit(Archive&, Reaction&);
template<class Archive> void visit(Archive&, const Reaction&);
template<class Archive> void visit(Archive&, Tolerances&);
template<class Archive> void visit(Archive&, const Tolerances&);
template<class Archive> void visit(Archive&, Budget&);
template<class Archive> void visit(Archive&, const Budget&);
template<class Archive> void visit(Archive&, SstConfig&);
template<class Archive> void visit(Archive&, const SstConfig&);
template<class Archive> void visit(Archive&, MaterialPolicyConfig&);
template<class Archive> void visit(Archive&, const MaterialPolicyConfig&);
template<class Archive> void visit(Archive&, ParticlePolicyConfig&);
template<class Archive> void visit(Archive&, const ParticlePolicyConfig&);
template<class Archive> void visit(Archive&, MeshMotionConfig&);
template<class Archive> void visit(Archive&, const MeshMotionConfig&);
template<class Archive> void visit(Archive&, ugkwp::ThermoInversionControls<PhysicalReal>&);
template<class Archive> void visit(Archive&, const ugkwp::ThermoInversionControls<PhysicalReal>&);
template<class Archive> void visit(Archive&, ugkwp::ChemistryControls<PhysicalReal>&);
template<class Archive> void visit(Archive&, const ugkwp::ChemistryControls<PhysicalReal>&);
template<class Archive> void visit(Archive&, ugkwp::gaswall::WallModelConfig<PhysicalReal>&);
template<class Archive> void visit(Archive&, const ugkwp::gaswall::WallModelConfig<PhysicalReal>&);
template<class Archive> void visit(Archive&, PhysicsConfig&);
template<class Archive> void visit(Archive&, const PhysicsConfig&);
template<class Archive> void visit(Archive&, ModelConfig&);
template<class Archive> void visit(Archive&, const ModelConfig&);
template<class Archive> void visit(Archive&, HostMesh&);
template<class Archive> void visit(Archive&, const HostMesh&);
template<class Archive> void visit(Archive&, SurfaceMesh&);
template<class Archive> void visit(Archive&, const SurfaceMesh&);
template<class Archive> void visit(Archive&, HostStageGeometry&);
template<class Archive> void visit(Archive&, const HostStageGeometry&);
template<class Archive> void visit(Archive&, HostState&);
template<class Archive> void visit(Archive&, const HostState&);
struct Encoder {
    Bytes data;
    void integer(std::uint64_t x,int bytes){for(int i=0;i<bytes;++i){data.push_back(static_cast<unsigned char>(x&255));x>>=8;}}
    void operator()(const Real& x){static_assert(sizeof(Real)==8&&std::numeric_limits<Real>::is_iec559,"checkpoint requires IEEE binary64");std::uint64_t bits;std::memcpy(&bits,&x,8);integer(bits,8);}
    void operator()(const float& x){
        if constexpr(std::is_same_v<PhysicalReal,float>){const Real wire=x;(*this)(wire);}
        else {
            static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"checkpoint requires IEEE binary32 profiles");
            std::uint32_t bits;std::memcpy(&bits,&x,4);integer(bits,4);
        }
    }
    void operator()(const int& x){integer(static_cast<std::uint32_t>(x),4);}
    void operator()(const unsigned& x){integer(x,4);}
    void operator()(const std::uint64_t& x){integer(x,8);}
    void operator()(const unsigned char& x){integer(x,1);}
    void operator()(const bool& x){integer(x?1:0,1);}
    void operator()(const std::string& x){integer(x.size(),8);data.insert(data.end(),x.begin(),x.end());}
    template<class T,std::size_t N>void operator()(const T(&x)[N]){for(auto& v:x)(*this)(v);}
    template<class T,std::size_t N>void operator()(const std::array<T,N>& x){for(auto& v:x)(*this)(v);}
    template<class T>void operator()(const std::vector<T>& x){integer(x.size(),8);for(auto& v:x)(*this)(v);}
    template<class T>typename std::enable_if<std::is_enum<T>::value>::type operator()(const T& x){int value=static_cast<int>(x);(*this)(value);}
    template<class T>typename std::enable_if<!std::is_enum<T>::value>::type operator()(const T& x){visit(*this,x);}
};
struct StreamingEncoder {
    int fd;Bytes data;std::uint64_t bytes=0,hash;
    explicit StreamingEncoder(int descriptor,std::uint64_t initialHash):fd(descriptor),hash(initialHash){data.reserve(65536);}
    void flush(){
        if(data.empty())return;
        std::size_t done=0;
        while(done<data.size()){
            const auto n=::write(fd,data.data()+done,data.size()-done);
            if(n<0&&errno==EINTR)continue;
            if(n<=0)throw std::runtime_error(std::string("write checkpoint payload: ")+std::strerror(errno));
            done+=static_cast<std::size_t>(n);
        }
        hash=checksum(data.data(),data.size(),hash);bytes+=data.size();data.clear();
    }
    void byte(unsigned char x){if(data.size()==65536)flush();data.push_back(x);}
    void integer(std::uint64_t x,int bytes){for(int i=0;i<bytes;++i){byte(static_cast<unsigned char>(x&255));x>>=8;}}
    void operator()(const Real& x){static_assert(sizeof(Real)==8&&std::numeric_limits<Real>::is_iec559,"checkpoint requires IEEE binary64");std::uint64_t bits;std::memcpy(&bits,&x,8);integer(bits,8);}
    void operator()(const float& x){
        if constexpr(std::is_same_v<PhysicalReal,float>){const Real wire=x;(*this)(wire);}
        else {
            static_assert(sizeof(float)==4&&std::numeric_limits<float>::is_iec559,"checkpoint requires IEEE binary32 profiles");
            std::uint32_t bits;std::memcpy(&bits,&x,4);integer(bits,4);
        }
    }
    void operator()(const int& x){integer(static_cast<std::uint32_t>(x),4);}
    void operator()(const unsigned& x){integer(x,4);}
    void operator()(const std::uint64_t& x){integer(x,8);}
    void operator()(const unsigned char& x){integer(x,1);}
    void operator()(const bool& x){integer(x?1:0,1);}
    void operator()(const std::string& x){integer(x.size(),8);for(unsigned char value:x)byte(value);}
    template<class T,std::size_t N>void operator()(const T(&x)[N]){for(auto& v:x)(*this)(v);}
    template<class T,std::size_t N>void operator()(const std::array<T,N>& x){for(auto& v:x)(*this)(v);}
    template<class T>void operator()(const std::vector<T>& x){integer(x.size(),8);for(auto& v:x)(*this)(v);}
    template<class T>typename std::enable_if<std::is_enum<T>::value>::type operator()(const T& x){int value=static_cast<int>(x);(*this)(value);}
    template<class T>typename std::enable_if<!std::is_enum<T>::value>::type operator()(const T& x){visit(*this,x);}
};
struct Decoder {
    const Bytes& data;std::size_t offset=0,limit=0;
    explicit Decoder(const Bytes& input):data(input),limit(input.size()){}
    std::uint64_t integer(int bytes){if(std::size_t(bytes)>limit-offset)throw std::runtime_error("truncated checkpoint");std::uint64_t x=0;for(int i=0;i<bytes;++i)x|=std::uint64_t(data[offset++])<<(8*i);return x;}
    void operator()(Real& x){const std::uint64_t bits=integer(8);std::memcpy(&x,&bits,8);}
    void operator()(float& x){
        if constexpr(std::is_same_v<PhysicalReal,float>){Real wire;(*this)(wire);x=static_cast<float>(wire);}
        else {const std::uint32_t bits=static_cast<std::uint32_t>(integer(4));std::memcpy(&x,&bits,4);}
    }
    void operator()(int& x){const auto bits=static_cast<std::uint32_t>(integer(4));std::int32_t value;std::memcpy(&value,&bits,4);x=value;}
    void operator()(unsigned& x){x=static_cast<unsigned>(integer(4));}
    void operator()(std::uint64_t& x){x=integer(8);}
    void operator()(unsigned char& x){x=static_cast<unsigned char>(integer(1));}
    void operator()(bool& x){auto v=integer(1);x=v!=0;}
    void operator()(std::string& x){const auto n=integer(8);if(n>limit-offset)throw std::runtime_error("invalid checkpoint string count");x.assign(reinterpret_cast<const char*>(data.data()+offset),static_cast<std::size_t>(n));offset+=n;}
    template<class T,std::size_t N>void operator()(T(&x)[N]){for(auto& v:x)(*this)(v);}
    template<class T,std::size_t N>void operator()(std::array<T,N>& x){for(auto& v:x)(*this)(v);}
    template<class T>void operator()(std::vector<T>& x){const auto n=integer(8);if(n>limit-offset)throw std::runtime_error("invalid checkpoint vector count");x.resize(static_cast<std::size_t>(n));for(auto& v:x)(*this)(v);}
    template<class T>typename std::enable_if<std::is_enum<T>::value>::type operator()(T& x){int value=0;(*this)(value);x=static_cast<T>(value);}
    template<class T>typename std::enable_if<!std::is_enum<T>::value>::type operator()(T& x){visit(*this,x);}
};
template<class Archive,class Value> void visitVec3Fields(Archive& a,Value& x){
    a(x.x);
    a(x.y);
    a(x.z);
}
template<class Archive,class Scalar> void visit(Archive& a,Vector3<Scalar>& x){visitVec3Fields(a,x);}
template<class Archive,class Scalar> void visit(Archive& a,const Vector3<Scalar>& x){visitVec3Fields(a,x);}
template<class Archive,class Value> void visitChemistryAuditFields(Archive& a,Value& x){
    a(x.speciesMassChange);a(x.massResidual);a(x.maximumElementResidual);a(x.energyResidual);
    a(x.maximumLocalError);a(x.integratedTime);a(x.acceptedSteps);a(x.rejectedSteps);a(x.nonlinearIterations);
}
template<class Archive> void visit(Archive& a,ugkwp::ChemistryAudit<PhysicalReal,Ns>& x){visitChemistryAuditFields(a,x);}
template<class Archive> void visit(Archive& a,const ugkwp::ChemistryAudit<PhysicalReal,Ns>& x){visitChemistryAuditFields(a,x);}
template<class Archive,class Value> void visitGasQFields(Archive& a,Value& x){
    a(x.mass);
    a(x.momentum);
    a(x.energy);
    a(x.species);
}
template<class Archive> void visit(Archive& a,GasQ& x){visitGasQFields(a,x);}
template<class Archive> void visit(Archive& a,const GasQ& x){visitGasQFields(a,x);}
template<class Archive,class Value> void visitGasPrimitiveFields(Archive& a,Value& x){
    a(x.rho);
    a(x.velocity);
    a(x.temperature);
    a(x.pressure);
    a(x.soundSpeed);
    a(x.Y);
}
template<class Archive> void visit(Archive& a,GasPrimitive& x){visitGasPrimitiveFields(a,x);}
template<class Archive> void visit(Archive& a,const GasPrimitive& x){visitGasPrimitiveFields(a,x);}
template<class Archive,class Value> void visitSolidQFields(Archive& a,Value& x){
    a(x.condensed);
    a(x.progress);
    a(x.pore);
    a(x.energy);
    a(x.porosity);
}
template<class Archive> void visit(Archive& a,SolidQ& x){visitSolidQFields(a,x);}
template<class Archive> void visit(Archive& a,const SolidQ& x){visitSolidQFields(a,x);}
template<class Archive,class Value> void visitSurfaceFrontFields(Archive& a,Value& x){
    a(x.baseVelocity);
    a(x.normal);
    a(x.area);
    Real reserved=0;a(reserved);
    a(x.normalVelocity);
    a(x.solidNormalVelocity);
    a(x.solidFront);
    a(x.gasFront);
}
template<class Archive> void visit(Archive& a,SurfaceFront& x){visitSurfaceFrontFields(a,x);}
template<class Archive> void visit(Archive& a,const SurfaceFront& x){visitSurfaceFrontFields(a,x);}
template<class Archive,class Value> void visitParticleQFields(Archive& a,Value& x){
    a(x.contactRelativeVelocity);
    a(x.contactMechanicalEnergy);
    a(x.id);
    a(x.cell);
    a(x.face);
    a(x.state);
    a(x.position);
    a(x.velocity);
    a(x.mass);
    a(x.energy);
    a(x.diameter);
    a(x.contactAge);
    a(x.contactDuration);
    a(x.contactArea);
    a(x.rng);
}
template<class Archive> void visit(Archive& a,ParticleQ& x){visitParticleQFields(a,x);}
template<class Archive> void visit(Archive& a,const ParticleQ& x){visitParticleQFields(a,x);}
template<class Archive,class Value> void visitSstQFields(Archive& a,Value& x){
    a(x.rhoK);
    a(x.rhoOmega);
}
template<class Archive> void visit(Archive& a,SstQ& x){visitSstQFields(a,x);}
template<class Archive> void visit(Archive& a,const SstQ& x){visitSstQFields(a,x);}
template<class Archive,class Value> void visitSstPrimitiveFields(Archive& a,Value& x){
    a(x.k);
    a(x.omega);
    a(x.eddyViscosity);
    a(x.blend1);
    a(x.blend2);
}
template<class Archive> void visit(Archive& a,SstPrimitive& x){visitSstPrimitiveFields(a,x);}
template<class Archive> void visit(Archive& a,const SstPrimitive& x){visitSstPrimitiveFields(a,x);}
template<class Archive,class Value> void visitSpeciesThermoFields(Archive& a,Value& x){
    a(x.R);
    a(x.cp0);
    a(x.cp1);
    a(x.e0);
    a(x.Tmin);
    a(x.Tmax);
    a(x.element);
    a(x.model);
    a(x.Tmid);
    a(x.nasa7);
    a(x.referencePressure);
    a(x.referenceTemperature);
    a(x.referenceEntropy);
    a(x.hasEntropyReference);
}
template<class Archive> void visit(Archive& a,SpeciesThermo& x){visitSpeciesThermoFields(a,x);}
template<class Archive> void visit(Archive& a,const SpeciesThermo& x){visitSpeciesThermoFields(a,x);}
template<class Archive,class Value> void visitCondensedThermoFields(Archive& a,Value& x){
    a(x.rho);
    a(x.cp0);
    a(x.cp1);
    a(x.e0);
    a(x.conductivity);
    a(x.Tmin);
    a(x.Tmax);
    a(x.element);
}
template<class Archive> void visit(Archive& a,CondensedThermo& x){visitCondensedThermoFields(a,x);}
template<class Archive> void visit(Archive& a,const CondensedThermo& x){visitCondensedThermoFields(a,x);}
template<class Archive,class Value> void visitReactionFields(Archive& a,Value& x){
    a(x.A);
    a(x.temperaturePower);
    a(x.activationEnergy);
    a(x.condensedNu);
    a(x.gasNu);
    a(x.order);
}
template<class Archive> void visit(Archive& a,Reaction& x){visitReactionFields(a,x);}
template<class Archive> void visit(Archive& a,const Reaction& x){visitReactionFields(a,x);}
template<class Archive,class Value> void visitTolerancesFields(Archive& a,Value& x){
    a(x.absoluteMass);
    a(x.relativeMass);
    a(x.absoluteEnergy);
    a(x.relativeEnergy);
    a(x.absoluteTemperature);
    a(x.relativeTemperature);
    a(x.absoluteGeometry);
    a(x.relativeGeometry);
    a(x.maxCouplingIterations);
    a(x.maxRetries);
}
template<class Archive> void visit(Archive& a,Tolerances& x){visitTolerancesFields(a,x);}
template<class Archive> void visit(Archive& a,const Tolerances& x){visitTolerancesFields(a,x);}
template<class Archive,class Value> void visitBudgetFields(Archive& a,Value& x){
    a(x.boundaryMass);
    a(x.boundarySpecies);
    a(x.boundaryElements);
    a(x.boundaryEnergy);
    a(x.boundaryMomentum);
    a(x.supportImpulse);
    a(x.supportWork);
    a(x.bodyWork);
    a(x.gclResidual);
    a(x.thinLayerGeometryDefect);
    a(x.thinLayerStressDefect);
    a(x.numericalEnergyResidual);
    a(x.turbulenceOmegaConstraint);
    a(x.turbulenceInventory);
    a(x.turbulenceProduction);
    a(x.turbulenceDissipation);
    a(x.turbulenceBoundaryFlux);
    a(x.consumedPackets);
}
template<class Archive> void visit(Archive& a,Budget& x){visitBudgetFields(a,x);}
template<class Archive> void visit(Archive& a,const Budget& x){visitBudgetFields(a,x);}
template<class Archive,class Value> void visitSstConfigFields(Archive& a,Value& x){
    a(x.a1);
    a(x.b1);
    a(x.betaStar);
    a(x.beta1);
    a(x.beta2);
    a(x.gamma1);
    a(x.gamma2);
    a(x.sigmaK1);
    a(x.sigmaK2);
    a(x.sigmaOmega1);
    a(x.sigmaOmega2);
    a(x.turbulentPrandtl);
    a(x.turbulentSchmidt);
    a(x.productionLimit);
    a(x.minimumK);
    a(x.minimumOmega);
}
template<class Archive> void visit(Archive& a,SstConfig& x){visitSstConfigFields(a,x);}
template<class Archive> void visit(Archive& a,const SstConfig& x){visitSstConfigFields(a,x);}
template<class Archive,class Value> void visitMaterialPolicyConfigFields(Archive& a,Value& x){
    a(x.minimumPorosity);
    a(x.maximumPorosity);
    a(x.enableSurfaceReactions);
    a(x.enablePoreOutflow);
    a(x.nSurfaceReactions);
    a(x.surfaceReactions);
    a(x.surfaceGasOrder);
    a(x.gasContactResistance);
    a(x.solidContactResistance);
}
template<class Archive> void visit(Archive& a,MaterialPolicyConfig& x){visitMaterialPolicyConfigFields(a,x);}
template<class Archive> void visit(Archive& a,const MaterialPolicyConfig& x){visitMaterialPolicyConfigFields(a,x);}
template<class Archive,class Value> void visitParticlePolicyConfigFields(Archive& a,Value& x){
    a(x.condensedIndex);
    a(x.maxFaceCrossings);
    a(x.heatTransferCoefficient);
    a(x.contactHeatTransferCoefficient);
    a(x.contactDuration);
    a(x.emissivity);
    a(x.contact);
}
template<class Archive> void visit(Archive& a,ParticlePolicyConfig& x){visitParticlePolicyConfigFields(a,x);}
template<class Archive> void visit(Archive& a,const ParticlePolicyConfig& x){visitParticlePolicyConfigFields(a,x);}
template<class Archive,class Value> void visitMeshMotionConfigFields(Archive& a,Value& x){
    a(x.policy);
    a(x.amplitude);
    a(x.spatialWaveNumber);
    a(x.spatialOrigin);
    a(x.angularFrequency);
    a(x.timeOrigin);
    if(hasThermalExpansion(x.policy)){
        a(x.volumetricExpansionCoefficient);
        a(x.referenceTemperature);
    }
}
template<class Archive> void visit(Archive& a,MeshMotionConfig& x){visitMeshMotionConfigFields(a,x);}
template<class Archive> void visit(Archive& a,const MeshMotionConfig& x){visitMeshMotionConfigFields(a,x);}
template<class Archive,class Value> void visitThermoInversionControlsFields(Archive& a,Value& x){
    a(x.minTemperature);a(x.maxTemperature);a(x.absoluteEnergyTolerance);
    a(x.relativeEnergyTolerance);a(x.absoluteTemperatureTolerance);
    a(x.relativeTemperatureTolerance);a(x.maximumIterations);
}
template<class Archive> void visit(Archive& a,ugkwp::ThermoInversionControls<PhysicalReal>& x){visitThermoInversionControlsFields(a,x);}
template<class Archive> void visit(Archive& a,const ugkwp::ThermoInversionControls<PhysicalReal>& x){visitThermoInversionControlsFields(a,x);}
template<class Archive,class Value> void visitChemistryControlsFields(Archive& a,Value& x){
    a(x.relativeTolerance);a(x.absoluteMassFractionTolerance);a(x.absoluteTemperatureTolerance);
    a(x.initialStep);a(x.minimumStep);a(x.maximumStep);a(x.newtonTolerance);
    a(x.maximumSteps);a(x.maximumRejectedSteps);a(x.maximumNewtonIterations);a(x.maximumLineSearchIterations);
    a(x.absoluteMassTolerance);a(x.relativeConservationTolerance);a(x.absoluteElementTolerance);a(x.thermo);
}
template<class Archive> void visit(Archive& a,ugkwp::ChemistryControls<PhysicalReal>& x){visitChemistryControlsFields(a,x);}
template<class Archive> void visit(Archive& a,const ugkwp::ChemistryControls<PhysicalReal>& x){visitChemistryControlsFields(a,x);}
template<class Archive,class Value> void visitWallModelConfigFields(Archive& a,Value& x){
    a(x.family);a(x.model);a(x.nodes);a(x.maxIterations);a(x.relativeTolerance);a(x.absoluteTolerance);
    a(x.stretch);a(x.turbulentPrandtl);a(x.turbulentSchmidt);a(x.enableSst);a(x.firstLayerInterface);
}
template<class Archive> void visit(Archive& a,ugkwp::gaswall::WallModelConfig<PhysicalReal>& x){visitWallModelConfigFields(a,x);}
template<class Archive> void visit(Archive& a,const ugkwp::gaswall::WallModelConfig<PhysicalReal>& x){visitWallModelConfigFields(a,x);}
template<class Archive,class Value> void visitPhysicsConfigFields(Archive& a,Value& x){
    a(x.wallModel);a(x.wallWorkspaceSlots);
    a(x.enableGas);
    a(x.gasMode);
    a(x.singleGasSpecies);
    a(x.gasThermoFingerprint);
    a(x.gasMechanismFingerprint);
    a(x.gasChemistryControls);
    a(x.meshMotion);
    a(x.particle);
    a(x.material);
    a(x.species);
    a(x.condensed);
    a(x.reactions);
    a(x.nReactions);
    a(x.nElements);
    a(x.permeability);
    a(x.poreViscosity);
    a(x.poreEffectiveDiffusivity);
    {
    a(x.gasViscosityModel);a(x.gasViscositySpecies);a(x.gasTransportFingerprint);
    for(int s=0;s<Ns;++s){a(x.gasSutherland[s].muRef);a(x.gasSutherland[s].TRef);a(x.gasSutherland[s].S);a(x.gasSutherland[s].molarMass);}
    a(x.gasMassRatioQuarter);a(x.gasWilkeDenominator);
    }
    a(x.gasViscosity);
    a(x.gasConductivity);
    a(x.gasDiffusivity);
    a(x.emissivity);
    a(x.ambientTemperature);
    a(x.gravity);
    a(x.enableReactions);
    a(x.enableParticles);
    a(x.enableSst);
    a(x.enableRadiation);
    a(x.reconstruction);
    a(x.sst);
    a(x.tolerances);
    a(x.minDt);
    a(x.maxDt);
    a(x.cfl);
    a(x.spatialOrder);
}
template<class Archive> void visit(Archive& a,PhysicsConfig& x){visitPhysicsConfigFields(a,x);}
template<class Archive> void visit(Archive& a,const PhysicsConfig& x){visitPhysicsConfigFields(a,x);}
template<class Archive,class Value> void visitModelConfigFields(Archive& a,Value& x){
    a(x.physics);
    a(x.speciesNames);
    a(x.condensedNames);
    a(x.elementNames);
    ugkp::thermal::visitParticleInletConfiguration(a,x.particleInlet);
    a(x.modelName);
    a(x.materialSource);
    a(x.mechanismSource);
    a(x.gasMechanismSource);
    a(x.gasMechanismSourceSha256);
    a(x.gasPhase);
}
template<class Archive> void visit(Archive& a,ModelConfig& x){visitModelConfigFields(a,x);}
template<class Archive> void visit(Archive& a,const ModelConfig& x){visitModelConfigFields(a,x);}
template<class Archive,class Value> void visitHostMeshFields(Archive& a,Value& x){
    a(x.referencePoints);
    a(x.points);
    a(x.oldPoints);
    a(x.cellCentres);
    a(x.faceCentres);
    a(x.areaVectors);
    a(x.meshVelocity);
    a(x.volumes);
    a(x.oldVolumes);
    a(x.wallDistance);
    a(x.faceOffsets);
    a(x.facePoints);
    a(x.owner);
    a(x.neighbour);
    a(x.periodicPartner);
    a(x.cellFaceOffsets);
    a(x.cellFaces);
    a(x.cellFaceSigns);
    a(x.boundaryKind);
    a(x.boundaryPrimitive);
    a(x.thermalBoundary);
    a(x.boundarySst);
    a(x.faceIds);
    a(x.geometryVersion);
    a(x.topologyHash);
}
template<class Archive> void visit(Archive& a,HostMesh& x){visitHostMeshFields(a,x);}
template<class Archive> void visit(Archive& a,const HostMesh& x){visitHostMeshFields(a,x);}
template<class Archive,class Value> void visitSurfaceMeshFields(Archive& a,Value& x){
    a(x.ablating);
    a(x.prescribedTopTraction);
    a(x.prescribedPressureGradient);
    a(x.edgeOwnerOffset);
    a(x.edgeNeighbourOffset);
    a(x.gasDistance);
    a(x.solidDistance);
    a(x.gasFace);
    a(x.solidFace);
    a(x.solidCell);
    a(x.edgeOwner);
    a(x.edgeNeighbour);
    a(x.persistentId);
    a(x.edgeLength);
    a(x.area);
    a(x.oldArea);
    a(x.sweptEdgeArea);
    a(x.edgeConormal);
    a(x.centre);
    a(x.normal);
    a(x.meshVelocity);
    a(x.baseVelocity);
    a(x.gasMapOffsets);
    a(x.gasMapFaces);
    a(x.gasMapWeights);
    a(x.normalOffsets);
    a(x.normalCoordinates);
    a(x.normalLayerMass);
    a(x.normalLayerVolume);
    a(x.oldNormalLayerVolume);
    a(x.normalThickness);
    a(x.normalPressure);
    a(x.normalPressureRate);
    a(x.bottomTemperature);
    a(x.topTemperature);
    a(x.bottomHeatFlux);
    a(x.topHeatFlux);
}
template<class Archive> void visit(Archive& a,SurfaceMesh& x){visitSurfaceMeshFields(a,x);}
template<class Archive> void visit(Archive& a,const SurfaceMesh& x){visitSurfaceMeshFields(a,x);}
template<class Archive,class Value> void visitHostStageGeometryFields(Archive& a,Value& x){
    a(x.interval);
    a(x.geometryVersion);
    a(x.topologyHash);
    a(x.oldVolume);
    a(x.newVolume);
    a(x.evaluationVolume);
    a(x.sweptVolume);
    a(x.areaVector);
    a(x.cellCentre);
    a(x.faceCentre);
    a(x.oldPoints);
    a(x.newPoints);
}
template<class Archive> void visit(Archive& a,HostStageGeometry& x){visitHostStageGeometryFields(a,x);}
template<class Archive> void visit(Archive& a,const HostStageGeometry& x){visitHostStageGeometryFields(a,x);}
template<class Archive,class Value> void visitGasSstIntegralAuditFields(Archive& a,Value& x){
    a(x.transportK);a(x.transportOmega);a(x.sourceK);a(x.sourceOmega);a(x.constraintK);a(x.constraintOmega);
}
template<class Archive> void visit(Archive& a,GasSstIntegralAudit& x){visitGasSstIntegralAuditFields(a,x);}
template<class Archive> void visit(Archive& a,const GasSstIntegralAudit& x){visitGasSstIntegralAuditFields(a,x);}
template<class Archive,class Value> void visitMaterialInventory(Archive& a,Value& state){
    constexpr bool reading=std::is_same_v<Archive,Decoder>;
    if constexpr(reading){
        const auto n=a.integer(8);
        if(n>(a.limit-a.offset)/(8*(Nc+Nr+Ns+2)))throw std::runtime_error("invalid checkpoint material count");
        state.solid.resize(n);state.checkpointCarry.resize(n);
    }else{
        if(state.checkpointCarry.empty()){a(state.solid);return;}
        if(state.checkpointCarry.size()!=state.solid.size())throw std::runtime_error("invalid checkpoint inventory carry count");
        a.integer(state.solid.size(),8);
    }
    const auto field=[&](auto& high,auto& low){
        if constexpr(reading){
            Real wire;a(wire);
            high=static_cast<std::decay_t<decltype(high)>>(wire);
            if(!std::isfinite(high))throw std::runtime_error("material inventory is not representable at this precision");
            low=static_cast<std::decay_t<decltype(low)>>(wire-Real(high));
        }else a(Real(high)+Real(low));
    };
    for(std::size_t i=0;i<state.solid.size();++i){
        auto& q=state.solid[i];auto& carry=state.checkpointCarry[i];
        for(int k=0;k<Nc;++k)field(q.condensed[k],carry.low[k]);
        a(q.progress);a(q.pore);field(q.energy,carry.energy);a(q.porosity);
    }
}
template<class Archive,class Value> void visitHostStateFields(Archive& a,Value& x){
    {a(x.particleSourceFaces);a(x.particleSourceResidualMass);}
    a(x.gasStages);
    a(x.solidStages);
    a(x.nextDt);
    a(x.lastAcceptedDt);
    a(x.radiationTime);
    a(x.stepsSinceCourant);
    a(x.gasMesh);
    a(x.solidMesh);
    a(x.surface);
    a(x.gas);
    a(x.gasChemistryAudit);
    if constexpr(std::is_same_v<PhysicalReal,Real>)a(x.solid);
    else visitMaterialInventory(a,x);
    a(x.surfaceFront);
    a(x.particles);
    a(x.sst);
    a(x.solidSweepRemainder);
    a(x.gasVoidFraction);
    a(x.normalEnthalpy);
    a(x.normalAcceptedWallHeat);
    a(x.gasSstAudit);

    a(x.time);
    a(x.acceptedSteps);
    a(x.rejectedSteps);
    a(x.commitSequence);
    a(x.budget);
}
template<class Archive> void visit(Archive& a,HostState& x){visitHostStateFields(a,x);}
template<class Archive> void visit(Archive& a,const HostState& x){visitHostStateFields(a,x);}
std::string systemError(const char* operation){return std::string(operation)+": "+std::strerror(errno);}
bool syncDirectory(const std::string& path,const char* purpose,std::string& error){
    const int fd=::open(path.c_str(),O_RDONLY|O_DIRECTORY);
    if(fd<0){error=systemError(purpose);return false;}
    const int sync=::fsync(fd);const int syncError=errno;const int close=::close(fd);
    if(sync||close){if(sync)errno=syncError;error=systemError(purpose);return false;}
    return true;
}
std::string parentDirectory(std::string path){
    while(path.size()>1&&path.back()=='/')path.pop_back();
    const auto slash=path.find_last_of('/');return slash==std::string::npos?".":(slash==0?"/":path.substr(0,slash));
}

#include "restart/CheckpointParticleHistory.inl"
#include "restart/CheckpointParticleDynamics.inl"
#include "restart/CheckpointMotion.inl"
template<class Archive> void encodeStatePayload(Archive& payload,const HostState& state,const ModelConfig& config){
        payload(state);
        writeMotionCarry(payload,state);
        if(state.gasMesh.gasBoundary&&ugkp::boundary::needsCheckpoint(*state.gasMesh.gasBoundary)) {
            std::vector<int> integers;std::vector<double> values;
            ugkp::boundary::encode(*state.gasMesh.gasBoundary,integers,values);
            payload.integer(0x31444e42474b5055ULL,8);
            payload(integers);payload(values);
        }
        if(!state.particles.empty()) {
            payload.integer(state.particles.size(),8);payload.integer(sizeof(GpuReal),1);
            for(const auto& particle:state.particles)encodeParticleHistory(payload,particle.thermal);
        }
        if(config.particlePhase.dynamics.dispersion || !state.particleSourceFaces.empty())
            encodeParticleSampling(payload,state,config.particlePhase.dynamics.dispersion);
        if(!state.gasTemperature.empty()){
            payload(state.gasTemperature);
            payload.integer(8+8*state.gasTemperature.size(),8);
            const unsigned char marker[8]={'C','H','M','T','N','U','M','1'};
            for(unsigned char value:marker)payload.integer(value,1);
        }
}
bool writeAll(int fd,const Bytes& bytes){std::size_t done=0;while(done<bytes.size()){const auto n=::write(fd,bytes.data()+done,bytes.size()-done);if(n<0&&errno==EINTR)continue;if(n<=0)return false;done+=static_cast<std::size_t>(n);}return true;}
}
bool writeCheckpoint(const std::string& directory,const ModelConfig& config,const HostState& state,std::string& error){
    std::string temp;int fd=-1;
    try{
        if(directory.empty()){error="empty checkpoint directory";return false;}
        ugkp::precision::beginPrecisionWrite(directory);
        Encoder configData;configData(config);
        configData.integer(0x32474643504b4755ULL,8);
        ugkp::thermal::visitParticlePhaseConfiguration(configData,config.particlePhase);
        ugkp::thermal::visitParticleContactConfiguration(configData,config.particleContact);
        configData.integer(0x314c4157504b4755ULL,8);
        configData(config.physics.wallModel.localStressCorrection);
        configData(config.particleContact.acceptanceCoverage);
        encodeParticleDynamics(configData,config.particlePhase.dynamics);
        Encoder header;
        header.integer(0x01020304,4);header.integer(sizeof(Real),4);
        header.integer(Ns,4);header.integer(Nc,4);header.integer(Nr,4);header.integer(Ne,4);
        header.integer(configData.data.size(),8);
        const auto payloadExtentOffset=header.data.size();header.integer(0,8);header.integer(0,8);
        const int directoryResult=::mkdir(directory.c_str(),0700);
        if(directoryResult!=0&&errno!=EEXIST){error=systemError("create checkpoint directory");return false;}

        if(!syncDirectory(parentDirectory(directory),"sync checkpoint parent directory entry",error))return false;
        struct stat st;if(::stat(directory.c_str(),&st)!=0||!S_ISDIR(st.st_mode)){error="checkpoint destination is not a directory";return false;}
        temp=directory+"/.state.chmt.XXXXXX";std::vector<char> name(temp.begin(),temp.end());name.push_back(0);fd=::mkstemp(name.data());temp=name.data();
        if(fd<0){error=systemError("create checkpoint temporary file");return false;}
        if(!writeAll(fd,header.data)||!writeAll(fd,configData.data))throw std::runtime_error(systemError("write checkpoint header"));
        StreamingEncoder payload(fd,checksum(configData.data.data(),configData.data.size()));
        encodeStatePayload(payload,state,config);payload.flush();
        Encoder extent;extent.integer(payload.bytes,8);extent.integer(payload.hash,8);
        std::size_t patched=0;
        while(patched<extent.data.size()){
            const auto n=::pwrite(fd,extent.data.data()+patched,extent.data.size()-patched,
                static_cast<off_t>(payloadExtentOffset+patched));
            if(n<0&&errno==EINTR)continue;
            if(n<=0)throw std::runtime_error(systemError("complete checkpoint header"));
            patched+=static_cast<std::size_t>(n);
        }
        if(::fsync(fd)!=0)throw std::runtime_error(systemError("fsync checkpoint"));
        if(::close(fd)!=0){fd=-1;error=systemError("close checkpoint");::unlink(temp.c_str());return false;}fd=-1;
        if(::rename(temp.c_str(),(directory+"/state.chmt").c_str())!=0){error=systemError("atomic checkpoint rename");::unlink(temp.c_str());return false;}temp.clear();
        if(!syncDirectory(directory,"sync checkpoint directory",error))return false;
        ugkp::precision::writeRestartPrecision(directory);
        error.clear();return true;
    }catch(const std::exception& e){if(fd>=0)::close(fd);if(!temp.empty())::unlink(temp.c_str());error=std::string("checkpoint write: ")+e.what();return false;}
}
bool readCheckpoint(const std::string& directory,const ModelConfig& expected,HostState& output,std::string& error){
    try{
        if(!ugkp::precision::checkRestartPrecision(directory,error))return false;
        std::ifstream input(directory+"/state.chmt",std::ios::binary|std::ios::ate);if(!input){error="cannot open checkpoint state.chmt";return false;}
        const auto size=input.tellg();if(size<0){error="cannot determine checkpoint size";return false;}
        Bytes bytes(static_cast<std::size_t>(size));input.seekg(0);if(!bytes.empty())input.read(reinterpret_cast<char*>(bytes.data()),size);if(!input){error="truncated checkpoint read";return false;}
        Decoder decoder(bytes);

        const std::uint64_t dimensions[]={0x01020304,sizeof(Real),Ns,Nc,Nr,Ne};
        for(auto value:dimensions)if(decoder.integer(4)!=value)throw std::runtime_error("checkpoint scalar/species dimensions mismatch");
        const auto configSize=decoder.integer(8),stateSize=decoder.integer(8),bodyChecksum=decoder.integer(8);
        if(configSize>bytes.size()-decoder.offset||stateSize!=bytes.size()-decoder.offset-configSize)
            throw std::runtime_error("checkpoint payload length mismatch");
        if(checksum(bytes.data()+decoder.offset,bytes.size()-decoder.offset)!=bodyChecksum)
            throw std::runtime_error("checkpoint checksum mismatch");
        const auto configEnd=decoder.offset+configSize,stateEnd=configEnd+stateSize;
        ModelConfig saved;decoder.limit=configEnd;

        {

            decoder(saved);
            {
                if(decoder.integer(8)!=0x32474643504b4755ULL)
                    throw std::runtime_error("checkpoint particle configuration extension mismatch");
                ugkp::thermal::visitParticlePhaseConfiguration(decoder,saved.particlePhase,true);
                ugkp::thermal::visitParticleContactConfiguration(decoder,saved.particleContact);

            }
            {
                if(decoder.integer(8)!=0x314c4157504b4755ULL)
                    throw std::runtime_error("checkpoint wall configuration extension mismatch");
                decoder(saved.physics.wallModel.localStressCorrection);
                if (decoder.offset < configEnd) {
                    decoder(saved.particleContact.acceptanceCoverage);
                    // Earlier wall records ended with a retired 32-bit option.
                    if(configEnd-decoder.offset==4)decoder.integer(4);
                }
            }
            if(decoder.offset<configEnd)decodeParticleDynamics(decoder,saved.particlePhase.dynamics);
            if(decoder.offset!=configEnd)throw std::runtime_error("checkpoint configuration length mismatch");

        }
        decoder.limit=stateEnd;
        HostState candidate;decoder(candidate);
        readMotionCarry(decoder,saved.physics.meshMotion.policy,expected.physics.meshMotion.policy,candidate);
        if(stateEnd-decoder.offset>=8) {
            const auto start=decoder.offset;
            if(decoder.integer(8)==0x31444e42474b5055ULL) {
                std::vector<int> integers;std::vector<double> values;decoder(integers);decoder(values);
                auto boundary=ugkp::boundary::decode(integers,values);
                if(boundary.faces.size()!=candidate.gasMesh.owner.size())throw std::runtime_error("checkpoint boundary size mismatch");
                candidate.gasMesh.gasBoundary=std::make_shared<const ugkp::boundary::Definition>(std::move(boundary));
            } else decoder.offset=start;
        }
        if(!candidate.particles.empty()){
            if(decoder.integer(8)!=candidate.particles.size())
                throw std::runtime_error("CHMT particle checkpoint history count mismatch");
            const auto width=decoder.integer(1);
            if(width!=4&&width!=8)throw std::runtime_error("invalid CHMT particle profile storage width");
            for(auto& particle:candidate.particles)
                decodeParticleHistory(decoder,particle,saved.particleContact.model,width==4);
        }
        if(saved.particlePhase.dynamics.dispersion || !candidate.particleSourceFaces.empty())
            decodeParticleSampling(decoder,candidate,saved.particlePhase.dynamics.dispersion);
        if(saved.particlePhase.dynamics.dispersion!=expected.particlePhase.dynamics.dispersion)
            candidate.particleSampling.clocks.resize(expected.particlePhase.dynamics.dispersion?candidate.particles.size():0);
        if(decoder.offset<stateEnd){
            const auto first=decoder.offset;
            decoder(candidate.gasTemperature);
            const auto size=decoder.offset-first;
            if(decoder.integer(8)!=size)throw std::runtime_error("invalid gas numerical field extent");
            const unsigned char marker[8]={'C','H','M','T','N','U','M','1'};
            for(auto ch:marker)if(decoder.integer(1)!=ch)throw std::runtime_error("invalid gas numerical field marker");
        }
        if(decoder.offset!=stateEnd)throw std::runtime_error("checkpoint state length mismatch");
        bindConfiguredGasPatches(candidate.gasMesh,output.gasMesh);
        if(!output.surface.ablating.empty()){
            if(output.surface.ablating.size()!=candidate.surface.solidFace.size())
                throw std::runtime_error("ablation selection does not cover checkpoint surface faces");
            candidate.surface.ablating=output.surface.ablating;
        }
        for(auto meshes:{std::make_pair(&output.gasMesh,&candidate.gasMesh),std::make_pair(&output.solidMesh,&candidate.solidMesh)}){
            if(meshes.first->boundaryPatch.empty())continue;
            if(meshes.first->boundaryPatch.size()!=meshes.second->owner.size())
                throw std::runtime_error("checkpoint boundary patches differ from configured input");
            meshes.second->boundaryPatch=meshes.first->boundaryPatch;
        }
        checkpointFields::mapInventories(saved,expected,candidate);
        checkpointFields::requireParticleHistory(candidate,expected);
        output=std::move(candidate);error.clear();return true;
    }catch(const std::exception& e){error=ugkp::diagnostics::inputError({36005,__FILE__,__func__,__LINE__,std::string("checkpoint read: ")+e.what()});return false;}
}
}
