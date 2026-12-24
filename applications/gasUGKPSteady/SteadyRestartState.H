#pragma once
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <string>



struct SteadyRestartState
{
    double boundaryTime=0;
    std::uint64_t iterations=0;
};
inline bool readSteadyRestartState(const std::string& path,SteadyRestartState& state)
{
    std::ifstream input(path);if(!input)return false;
    SteadyRestartState candidate;
    std::string key;
    while(input>>key)
    {
        if(key=="boundaryTime")input>>candidate.boundaryTime;
        // Older gas-only writes called this iteration count sampleCount.
        else if(key=="iterations" || key=="sampleCount")input>>candidate.iterations;
        else {std::string rest;std::getline(input,rest);}
        if(!input)return false;
    }
    state=candidate;return true;
}
inline bool writeSteadyRestartState(const std::string& path,const SteadyRestartState& state)
{
    std::ofstream output(path);output<<std::setprecision(17)
        <<"boundaryTime "<<state.boundaryTime<<'\n'
        <<"iterations "<<state.iterations<<'\n';
    return bool(output);
}
