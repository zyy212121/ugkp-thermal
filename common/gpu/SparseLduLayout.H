#pragma once
#include "SparseConjugateGradient.H"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ugkp::gpu::sparseLduDetail {
struct Layout {
    std::vector<int> offsets,columns,entrySource,entryKind,boundaryOffsets,boundaryIndices;
};

inline Layout buildLayout(const SparseLduView& matrix){
    const int n=matrix.rows,nf=matrix.faces,nb=matrix.boundaryFaces;
    if(n<0 || nf<0 || nb<0)throw std::length_error("negative sparse LDU extent");
    const auto base=n+2LL*nf;
    constexpr int limit=std::numeric_limits<int>::max();
    if(base>limit || (base+nb>limit && std::count_if(matrix.boundaryNeighbour,matrix.boundaryNeighbour+nb,
        [](int neighbour){return neighbour>=0;})>limit-base))
        throw std::length_error("sparse LDU entries exceed int offsets");

    struct Cursor {int entry=0,boundary=0;};
    std::vector<Cursor> next(n);
    for(int f=0;f<nf;++f){++next[matrix.neighbour[f]].entry;++next[matrix.owner[f]].entry;}
    for(int f=0;f<nb;++f){
        auto& row=next[matrix.boundaryOwner[f]];
        ++row.boundary;
        if(matrix.boundaryNeighbour[f]>=0)++row.entry;
    }

    Layout layout;
    layout.offsets.resize(std::size_t(n)+1);
    layout.boundaryOffsets.resize(layout.offsets.size());
    for(int c=0;c<n;++c){
        auto& row=next[c];
        layout.offsets[c+1]=layout.offsets[c]+1+row.entry;
        layout.boundaryOffsets[c+1]=layout.boundaryOffsets[c]+row.boundary;
        row={layout.offsets[c],layout.boundaryOffsets[c]};
    }
    layout.columns.resize(layout.offsets.back());
    layout.entrySource.resize(layout.columns.size());
    layout.entryKind.resize(layout.columns.size());
    layout.boundaryIndices.resize(nb);
    const auto put=[&](int row,int column,int source,int kind){
        const int pos=next[row].entry++;
        layout.columns[pos]=column;layout.entrySource[pos]=source;layout.entryKind[pos]=kind;
    };
    for(int c=0;c<n;++c)put(c,c,c,0);
    for(int f=0;f<nf;++f){
        const int own=matrix.owner[f],neighbour=matrix.neighbour[f];
        put(neighbour,own,f,1);put(own,neighbour,f,2);
    }
    for(int f=0;f<nb;++f){
        const int own=matrix.boundaryOwner[f],neighbour=matrix.boundaryNeighbour[f];
        layout.boundaryIndices[next[own].boundary++]=f;
        if(neighbour>=0)put(own,neighbour,f,3);
    }
    return layout;
}
}
