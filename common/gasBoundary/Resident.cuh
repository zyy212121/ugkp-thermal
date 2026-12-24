#pragma once
#include "Definition.H"
#include <cuda_runtime.h>
#include <cstring>
#include <utility>

namespace ugkp { namespace boundary {
class Resident {
    Face* faces_=nullptr;
    Function* functions_=nullptr;
    Term* terms_=nullptr;
    WedgePatch* wedges_=nullptr;
    cudaStream_t stream_=nullptr;
    int faceCount_=0,wedgeCount_=0;
    bool noSwirl_=false;
    template<class T> static bool copy(T*& dst,const std::vector<T>& src,cudaStream_t stream,std::string& error) {
        if(src.empty())return true;
        auto code=cudaMalloc(reinterpret_cast<void**>(&dst),src.size()*sizeof(T));
        if(code==cudaSuccess)code=cudaMemcpyAsync(dst,src.data(),src.size()*sizeof(T),cudaMemcpyHostToDevice,stream);
        if(code!=cudaSuccess){error=cudaGetErrorString(code);return false;}return true;
    }
public:
    Resident()=default;
    Resident(const Resident&)=delete;
    Resident& operator=(const Resident&)=delete;
    ~Resident(){clear();}
    void clear(){
        if(faces_||functions_||terms_||wedges_)cudaStreamSynchronize(stream_);
        if(faces_)cudaFree(faces_);
        if(functions_)cudaFree(functions_);
        if(terms_)cudaFree(terms_);
        if(wedges_)cudaFree(wedges_);
        faces_=nullptr;functions_=nullptr;terms_=nullptr;wedges_=nullptr;
        faceCount_=wedgeCount_=0;noSwirl_=false;
    }
    void swap(Resident& b)noexcept {
        std::swap(faces_,b.faces_);std::swap(functions_,b.functions_);std::swap(terms_,b.terms_);
        std::swap(wedges_,b.wedges_);std::swap(stream_,b.stream_);
        std::swap(faceCount_,b.faceCount_);std::swap(wedgeCount_,b.wedgeCount_);
        std::swap(noSwirl_,b.noSwirl_);
    }
    View view()const {
        return {faces_,functions_,terms_,faceCount_,wedges_,wedgeCount_,noSwirl_};
    }
    bool configure(const Definition& input,cudaStream_t stream,std::string& error) {
        try{validate(input);}catch(const std::exception& e){error=e.what();return false;}
        // The input outlives the stream synchronization below. Retaining a
        // second host copy of all internal and boundary faces is unnecessary.
        Resident next;next.stream_=stream;
        next.faceCount_=int(input.faces.size());next.wedgeCount_=int(input.wedges.size());
        next.noSwirl_=input.noSwirl;
        bool ok=copy(next.faces_,input.faces,stream,error)
            &&copy(next.functions_,input.functions,stream,error)
            &&copy(next.terms_,input.terms,stream,error)
            &&copy(next.wedges_,input.wedges,stream,error);

        const auto code=cudaStreamSynchronize(stream);
        if(code!=cudaSuccess){error=cudaGetErrorString(code);ok=false;}
        if(!ok)return false;
        swap(next);return true;
    }
};


template<class State,class Copy> bool publish(const Definition& d,State& s,Copy copy) {
    using Real=std::remove_pointer_t<decltype(s.gasBoundaryP)>;
    const auto n=d.faces.size();std::vector<int> integers(n);std::vector<Real> values(n);
#define INT_FIELD(member,field) \
    for(std::size_t i=0;i<n;++i)integers[i]=d.faces[i].member; \
    if(!copy(s.gasBoundary##field,integers)||!copy(s.riemannBoundary##field,integers))return false
    INT_FIELD(geometry,Kind);INT_FIELD(rhoMode,RhoFix);INT_FIELD(uMode,UFix);
    INT_FIELD(pMode,PFix);INT_FIELD(tMode,TFix);INT_FIELD(wave,PWave);
#undef INT_FIELD
#define VALUE_FIELD(member,field) \
    for(std::size_t i=0;i<n;++i)values[i]=Real(d.faces[i].member); \
    if(!copy(s.gasBoundary##field,values)||!copy(s.riemannBoundary##field,values))return false
    VALUE_FIELD(value[Density],Rho);VALUE_FIELD(value[Ux],Ux);VALUE_FIELD(value[Uy],Uy);VALUE_FIELD(value[Uz],Uz);
    VALUE_FIELD(value[Pressure],P);VALUE_FIELD(value[Temperature],T);
    VALUE_FIELD(waveGamma,PWaveGamma);VALUE_FIELD(waveFieldInf,PWaveFieldInf);VALUE_FIELD(waveLInf,PWaveLInf);
#undef VALUE_FIELD
    return true;
}
}}
