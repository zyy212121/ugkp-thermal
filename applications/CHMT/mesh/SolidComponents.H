#pragma once
#include "core/HostState.H"

namespace chmt {
struct SolidComponents {
    std::vector<int> component;
    int bodies=0;
    std::uint64_t hash=0;
    bool update(const HostMesh& mesh,std::string& error){
        const std::size_t cells=mesh.volumes.size();
        if(mesh.topologyHash&&hash==mesh.topologyHash&&component.size()==cells)return true;
        hash=0;bodies=0;component.assign(cells,-1);
        std::vector<int> pending;
        for(std::size_t start=0;start<cells;++start){
            if(component[start]>=0)continue;
            const int body=bodies++;
            component[start]=body;pending.push_back(int(start));
            while(!pending.empty()){
                const int c=pending.back();pending.pop_back();
                const int first=mesh.cellFaceOffsets[c],end=mesh.cellFaceOffsets[c+1];
                if(first<0||end<first||std::size_t(end)>mesh.cellFaces.size()){error="invalid solid mesh cell incidence";return false;}
                for(int k=first;k<end;++k){
                    const int f=mesh.cellFaces[k];
                    if(f<0||std::size_t(f)>=mesh.owner.size()){error="invalid solid mesh face incidence";return false;}
                    int other=mesh.owner[f]==c?mesh.neighbour[f]:mesh.owner[f];
                    if(other<0&&!mesh.periodicPartner.empty()&&mesh.periodicPartner[f]>=0){
                        const int mate=mesh.periodicPartner[f];
                        if(std::size_t(mate)>=mesh.owner.size()){error="invalid solid mesh cyclic pair";return false;}
                        other=mesh.owner[mate];
                    }
                    if(other>=int(cells)){error="invalid solid mesh neighbour";return false;}
                    if(other>=0&&component[other]<0){component[other]=body;pending.push_back(other);}
                }
            }
        }
        hash=mesh.topologyHash;return true;
    }
};
}
