#include "SparseLduLayout.H"
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <stdexcept>

namespace {
std::size_t requests=0, largestRequest=std::numeric_limits<std::size_t>::max();
}

void* operator new(std::size_t size){
    ++requests;
    if(size<=largestRequest){
        if(auto* p=std::malloc(size?size:1))return p;
    }
    throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept {std::free(p);}
void operator delete(void* p,std::size_t) noexcept {::operator delete(p);}

namespace {
using ugkp::gpu::SparseLduView;
using ugkp::gpu::sparseLduDetail::buildLayout;
using ugkp::gpu::sparseLduDetail::Layout;

void require(bool ok,const char* why){if(!ok)throw std::runtime_error(why);}

void expectLayout(const SparseLduView& matrix,const Layout& expected){
    const auto result=buildLayout(matrix);
    require(result.offsets==expected.offsets,"row offsets differ");
    require(result.columns==expected.columns,"columns differ");
    require(result.entrySource==expected.entrySource,"entry sources differ");
    require(result.entryKind==expected.entryKind,"entry kinds differ");
    require(result.boundaryOffsets==expected.boundaryOffsets,"boundary offsets differ");
    require(result.boundaryIndices==expected.boundaryIndices,"boundary indices differ");
}

void checkOrder(){
    expectLayout({},{{0},{},{},{},{0},{}});
    expectLayout({3},{{0,1,2,3},{0,1,2},{0,1,2},{0,0,0},{0,0,0,0},{}});
    const int owner[]={3,0,3,2,1}, neighbour[]={2,0,2,1,3};
    const int boundaryOwner[]={2,0,2,3,1,2,0}, boundaryNeighbour[]={-1,4,-2,3,0,4,-9};
    expectLayout({5,5,7,owner,neighbour,boundaryOwner,boundaryNeighbour},{
        {0,4,8,13,18,19},
        {0,0,0,4, 1,2,3,0, 2,3,3,1,4, 3,2,2,1,3, 4},
        {0,1,1,1, 1,3,4,4, 2,0,2,3,5, 3,0,2,4,3, 4},
        {0,1,2,3, 0,1,2,3, 0,1,1,2,3, 0,2,2,1,3, 0},
        {0,2,3,6,7,7},{1,6,4,0,2,5,3}
    });
}

void checkAllocationBound(){
    constexpr int n=4096;
    std::vector<int> owner(n),neighbour(n);
    for(int i=0;i<n;++i){owner[i]=i;neighbour[i]=(i+1)%n;}
    const auto before=requests;
    const auto result=buildLayout({n,n,n,owner.data(),neighbour.data(),owner.data(),neighbour.data()});
    const auto used=requests-before;
    require(result.columns.size()==4*n && result.boundaryIndices.size()==n,"incomplete ring layout");
    std::printf("ring: %zu allocation requests (limit 12)\n",used);
    require(used<=12,"allocation count grows with populated rows");
}

void checkExtents(){
    const int row=0, local[]={0,-1,-2};
    auto rejected=[](const SparseLduView& matrix){
        try{buildLayout(matrix);}catch(const std::length_error&){return true;}
        return false;
    };
    largestRequest=1024*1024;
    require(rejected({-1}),"negative row count accepted");
    require(rejected({1,-1}),"negative face count accepted");
    require(rejected({1,0,-1}),"negative boundary count accepted");
    require(rejected({INT_MAX,1,0,&row,&row}),"internal entries overflowed");
    require(rejected({INT_MAX,0,1,nullptr,nullptr,&row,local}),"local boundary entries overflowed");
    const int owners[]={0,0,0};
    bool allocationFailed=false;
    try{buildLayout({INT_MAX-1,0,3,nullptr,nullptr,owners,local});}
    catch(const std::bad_alloc&){allocationFailed=true;}
    largestRequest=std::numeric_limits<std::size_t>::max();
    require(allocationFailed,"representable entry count did not propagate allocation failure");
}
}

int main(){
    try{checkOrder();checkAllocationBound();checkExtents();}
    catch(const std::exception& error){std::fprintf(stderr,"FAIL: %s\n",error.what());return 1;}
    std::puts("PASS: six ordered sparse LDU tables, bounded allocations and int extents");
}
