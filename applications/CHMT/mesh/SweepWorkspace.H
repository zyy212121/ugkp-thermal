#ifndef CHMT_MESH_SWEEP_WORKSPACE_H
#define CHMT_MESH_SWEEP_WORKSPACE_H
#include "mesh/GeometryDiagnostics.H"
#include "core/HostState.H"
#include "mesh/GeometryGpu.H"
#include <algorithm>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace chmt { namespace sweep_detail {


struct WorkspaceLimit : std::bad_alloc {};
inline std::size_t product(std::size_t a,std::size_t b) {
    if(b && a>std::numeric_limits<std::size_t>::max()/b)throw WorkspaceLimit{};
    return a*b;
}
inline std::size_t sum(std::size_t a,std::size_t b) {
    if(a>std::numeric_limits<std::size_t>::max()-b)throw WorkspaceLimit{};
    return a+b;
}
struct Budget {
    std::size_t live=0;
    std::size_t& peak;
    Budget(std::size_t,std::size_t& highWater):peak(highWater) {}
    void check(std::size_t bytes)const {(void)sum(live,bytes);}
    void acquired(std::size_t bytes) {live+=bytes;peak=std::max(peak,live);}
    void released(std::size_t bytes) {live-=bytes;}
};
template<class T> struct Allocator {
    using value_type=T;
    Budget* budget=nullptr;
    Allocator()=default;
    explicit Allocator(Budget& b):budget(&b) {}
    template<class U> Allocator(const Allocator<U>& a):budget(a.budget) {}
    T* allocate(std::size_t n) {
        const std::size_t bytes=product(n,sizeof(T));
        if(!budget)throw WorkspaceLimit{};
        budget->check(bytes);
        T* result=std::allocator<T>{}.allocate(n);
        budget->acquired(bytes);
        return result;
    }
    void deallocate(T* p,std::size_t n) {
        std::allocator<T>{}.deallocate(p,n);budget->released(n*sizeof(T));
    }
    template<class U> bool operator==(const Allocator<U>& a)const {return budget==a.budget;}
    template<class U> bool operator!=(const Allocator<U>& a)const {return !(*this==a);}
};
template<class T> using Vector=std::vector<T,Allocator<T>>;
using Reals=Vector<Real>;
using Points=Vector<Vec3>;
using Rows=Vector<Reals>;




} }
#endif
