#pragma once
#include "IOdictionary.H"
#include "GpuPrecisionTypes.H"
#include "ParticleGasDynamicsApi.H"
#include "ParticleRestartIO.H"
#include <limits>
#include <fstream>
#include <vector>

namespace Foam {

inline ugkp::exchange::Dynamics readParticleGasDynamics(const dictionary& ugkwpProps)
{
    const dictionary* model = ugkwpProps.found("particleNearWallGas")
      ? &ugkwpProps.subDict("particleNearWallGas") : nullptr;
    const word name = model ? model->lookupOrDefault<word>("model", "cellMean") : word("cellMean");
    if (name != "wallProfile" && name != "cellMean")
    {
        FatalIOErrorInFunction(*model)
            << "particleNearWallGas model must be cellMean or wallProfile, not " << name
            << exit(FatalIOError);
    }
    const bool drag = model ? model->lookupOrDefault<bool>("drag", true) : true;
    const dictionary forces = ugkwpProps.subOrEmptyDict("particleForces");
    const dictionary dispersionDict = forces.subOrEmptyDict("turbulentDispersion");
    const dictionary liftDict = forces.subOrEmptyDict("lift");
    const word dispersionName = dispersionDict.lookupOrDefault<word>("model", "none");
    const word liftName = liftDict.lookupOrDefault<word>("model", "none");
    if (dispersionName != "none" && dispersionName != "eddyInteraction")
    {
        FatalIOErrorInFunction(dispersionDict)
            << "particleForces.turbulentDispersion model must be none or eddyInteraction, not "
            << dispersionName << exit(FatalIOError);
    }
    if (liftName != "none" && liftName != "saffmanMei")
    {
        FatalIOErrorInFunction(liftDict)
            << "particleForces.lift model must be none or saffmanMei, not " << liftName
            << exit(FatalIOError);
    }
    const bool dispersion = dispersionName=="eddyInteraction";
    const scalar timeScale = dispersion ? dispersionDict.lookupOrDefault<scalar>("timeScaleConstant", 0.15) : 0.15;
    if (dispersion && (!ugkp::particleRestart::finiteBinary64(timeScale)
        || !(timeScale>0) || timeScale>std::numeric_limits<GpuReal>::max() || !(GpuReal(timeScale)>0)))
        FatalIOErrorInFunction(dispersionDict)
            << "particle turbulent dispersion timeScaleConstant must be finite and positive at solver precision"
            << exit(FatalIOError);
    return {name=="wallProfile",drag,dispersion,liftName=="saffmanMei",timeScale};
}

struct ParticleSamplingSnapshot : ugkp::exchange::ParticleSamplingHistory
{
    bool enabled=false;

    void write(std::ostream& os) const
    {
        if (enabled) ugkp::particleRestart::writeSamplingHistory
            (os,clocks.size(),clocks.data(),serials.size(),serials.data());
    }
};

class ResidentParticleGasDynamics
{
    using SamplingTransfer=ugkp::exchange::SamplingTransfer;
    int count_=0, sources_=-1;
    bool dispersion_=false;
    std::streamoff offset_=-1;

public:
    void locateHistory(std::istream& is,int count)
    {
        count_=count;
        if (is.peek()!=std::char_traits<char>::eof()) offset_=is.tellg();
    }

    template<class Check>
    void configure(void* handle,const dictionary& properties,const fileName& path,Check check)
    {
        const auto controls=readParticleGasDynamics(properties);
        int source=0;
        dispersion_=controls.dispersion;
        check(ugkwpGpuResidentStrictConfigureParticleGasDynamics(handle,&controls,&source,&sources_),
            "configure GPU resident particle gas dynamics");
        static const char* sources[] =
            {"cellMean","molecularSublayer","wallFunctionSublayer","boundaryLayerProfile"};
        Info<< "Particle near-wall gas: model=" << controls.wallName()
            << " drag=" << controls.wallDrag << " source=" << sources[source] << endl
            << "Particle forces: turbulentDispersion=" << controls.dispersionName()
            << " timeScaleConstant=" << controls.dispersionTimeScale
            << " lift=" << controls.liftName()
            << " nearWallSource=" << sources[source] << endl;
        if (sources_<0) return;
        const int clocksToLoad=dispersion_ ? count_ : 0;
        if (offset_<0)
        {
            if (clocksToLoad) check(ugkwpGpuResidentStrictParticleSamplingHistory
                (handle,count_,sources_,nullptr,nullptr,SamplingTransfer::initialize),"initialise legacy particle sampling history");
            return;
        }
        std::ifstream is(path.c_str(),std::ios::binary);
        is.seekg(offset_,std::ios::beg);
        std::vector<double> clocks(clocksToLoad);
        std::vector<unsigned long long> serials(sources_);
        try
        {
            ugkp::particleRestart::readSamplingHistory(is,clocksToLoad,clocks.data(),sources_,serials.data());
        }
        catch(const std::exception& e)
        {
            FatalErrorInFunction << "Invalid particle sampling history in " << path
                << ": " << e.what() << exit(FatalError);
        }
        check(ugkwpGpuResidentStrictParticleSamplingHistory(handle,clocksToLoad,sources_,
            clocks.data(),serials.data(),SamplingTransfer::restore),"restore particle sampling history");
    }

    template<class Check>
    ParticleSamplingSnapshot snapshot(void* handle,int count,Check check) const
    {
        ParticleSamplingSnapshot out;
        if (sources_<0) return out;
        out.enabled=true;
        const int clocksToWrite=dispersion_ ? count : 0;
        out.clocks.resize(clocksToWrite);
        out.serials.resize(sources_);
        check(ugkwpGpuResidentStrictParticleSamplingHistory(handle,clocksToWrite,sources_,
            out.clocks.data(),out.serials.data(),SamplingTransfer::download),"download particle sampling history");
        return out;
    }
};
}
