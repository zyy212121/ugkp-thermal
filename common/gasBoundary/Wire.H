#pragma once
#include "Definition.H"
namespace ugkp { namespace boundary {
constexpr int FaceInts=16,FaceReals=12,FunctionInts=4;
constexpr int WedgeWireVersion=0x57444731; // WDG1, optional trailer
constexpr int LegacyFaceInts=14,LegacyFaceReals=11,LegacyComponents=6;


inline std::vector<unsigned char> termUsage(const Definition& d) {
    std::vector<unsigned char> usage(d.terms.size(),0);
    for(const auto& f:d.functions)if(f.begin>=0&&f.count>0)
        for(std::size_t i=std::size_t(f.begin),end=i+std::size_t(f.count);i<end&&i<usage.size();++i)
            usage[i]|=f.kind==FunctionKind::Polynomial?2:1;
    return usage;
}
inline void encode(const Definition& d,std::vector<int>& iv,std::vector<double>& rv) {
    validate(d);
    iv={int(d.faces.size()),int(d.functions.size()),int(d.terms.size())};rv.clear();
    for(const auto& f:d.faces) {
        for(int v:{f.geometry,f.rhoMode,f.uMode,f.pMode,f.tMode,f.wave})iv.push_back(v);
        for(int v:f.function)iv.push_back(v);
        for(double v:{f.waveGamma,f.waveFieldInf,f.waveLInf,f.pressureGamma,f.temperatureGamma})rv.push_back(v);
        for(double v:f.value)rv.push_back(v);
        iv.push_back(f.compressiblePressure);iv.push_back(f.compositionMode);iv.push_back(f.solidMode);
    }
    for(const auto& f:d.functions) {
        for(int v:{int(f.kind),int(f.bounds),f.begin,f.count})iv.push_back(v);
        rv.push_back(f.constant);
    }
    const auto usage=termUsage(d);
    for(std::size_t i=0;i<d.terms.size();++i) {
        const auto& t=d.terms[i];
        rv.push_back(usage[i]==2?double(t.coefficient()):t.time);
        rv.push_back(double(t.value));
    }
    if(!d.wedges.empty()) {
        iv.insert(iv.end(),{WedgeWireVersion,int(d.wedges.size()),int(d.noSwirl)});
        for(const auto& w:d.wedges) {
            iv.push_back(w.begin);iv.push_back(w.count);
            for(auto x:w.axis)rv.push_back(x);
            for(auto x:w.centreNormal)rv.push_back(x);
            for(auto x:w.faceTransform)rv.push_back(x);
        }
    }
}
inline Definition decode(const std::vector<int>& iv,const std::vector<double>& rv) {
    if(iv.size()<3||iv[0]<0||iv[1]<0||iv[2]<0)throw std::runtime_error("invalid boundary wire counts");


    const auto matches=[&](int ints,int reals) {
        return iv.size()==3+std::size_t(iv[0])*ints+std::size_t(iv[1])*FunctionInts
            &&rv.size()==std::size_t(iv[0])*reals+iv[1]+std::size_t(iv[2])*2;
    };
    const bool current=matches(FaceInts,FaceReals);
    const bool legacy=!current&&matches(LegacyFaceInts,LegacyFaceReals);
    int patches=0;
    if(!current&&!legacy) {
        const std::size_t head=3+std::size_t(iv[0])*FaceInts+std::size_t(iv[1])*FunctionInts;
        const std::size_t reals=std::size_t(iv[0])*FaceReals+iv[1]+std::size_t(iv[2])*2;
        if(iv.size()<head+3 || iv[head]!=WedgeWireVersion || iv[head+1]<=0 || iv[head+1]>iv[0]
            || (iv[head+2]!=0&&iv[head+2]!=1) || iv.size()!=head+3+2*std::size_t(iv[head+1])
            || rv.size()!=reals+15*std::size_t(iv[head+1]))
            throw std::runtime_error("invalid boundary wire size or wedge trailer");
        patches=iv[head+1];
    }
    const int components=legacy?LegacyComponents:Components;
    Definition d;d.faces.resize(iv[0]);d.functions.resize(iv[1]);d.terms.resize(iv[2]);
    std::size_t i=3,j=0;
    for(auto& f:d.faces) {
        f.geometry=iv[i++];f.rhoMode=iv[i++];f.uMode=iv[i++];f.pMode=iv[i++];f.tMode=iv[i++];f.wave=iv[i++];
        for(int c=0;c<components;++c)f.function[c]=iv[i++];
        f.compressiblePressure=iv[i++];f.compositionMode=iv[i++];
        if(!legacy)f.solidMode=iv[i++];
        f.waveGamma=rv[j++];f.waveFieldInf=rv[j++];f.waveLInf=rv[j++];f.pressureGamma=rv[j++];f.temperatureGamma=rv[j++];
        for(int c=0;c<components;++c)f.value[c]=rv[j++];
    }
    for(auto& f:d.functions){f.kind=FunctionKind(iv[i++]);f.bounds=Bounds(iv[i++]);f.begin=iv[i++];f.count=iv[i++];f.constant=rv[j++];}
    const auto usage=termUsage(d);
    for(std::size_t k=0;k<d.terms.size();++k) {
        auto& t=d.terms[k];const double x=rv[j++],y=rv[j++];
        t.time=usage[k]==2?GpuTime(0):x;
        if(usage[k]&2)t.setCoefficient(GpuReal(x));
        t.value=GpuReal(y);
    }
    if(patches) {
        d.noSwirl=iv[i+2]!=0;i+=3;
        d.wedges.resize(patches);
        for(auto& w:d.wedges) {
            w.begin=iv[i++];w.count=iv[i++];
            for(auto& x:w.axis)x=GpuReal(rv[j++]);
            for(auto& x:w.centreNormal)x=GpuReal(rv[j++]);
            for(auto& x:w.faceTransform)x=GpuReal(rv[j++]);
        }
    }
    validate(d);return d;
}
}}
