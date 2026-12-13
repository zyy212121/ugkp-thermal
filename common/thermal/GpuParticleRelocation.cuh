#pragma once

// A point inside every plane has no exit face. Once any participating lane
// sees an exit, finish each lane's search over its own remaining planes.
__device__ int relocationExitPlane
(
    const DeviceState& s, int cell,
    GPU_OPERATOR_GEOMETRY x, GPU_OPERATOR_GEOMETRY y, GPU_OPERATOR_GEOMETRY z
)
{
    const auto tolerance = cellClassificationTolerance(s, cell);
    const int begin = s.cellPlaneStart[cell];
    const int end = begin + s.cellPlaneCount[cell];
    for (int p = begin; p < end; ++p)
    {
        const auto distance = facePlaneDistance(s, p, x, y, z);
        const bool outside = distance > tolerance;
#ifdef __CUDA_ARCH__
        if (!__any_sync(__activemask(), outside)) continue;
#else
        if (!outside) continue;
#endif
        int plane = outside ? p : -1;
        auto largest = outside ? distance : tolerance;
        for (int next = p + 1; next < end; ++next)
        {
            const auto other = facePlaneDistance(s, next, x, y, z);
            if (other > largest)
            {
                largest = other;
                plane = next;
            }
        }
        return plane;
    }
    return -1;
}

__device__ __forceinline__ bool closedRelocationFace(int kind)
{
    return kind==ParticleFaceKinds::contact || kind==1 || kind==2;
}

__device__ __noinline__ int recoverSweptWallPosition(DeviceState& s,int i,int cell,int plane)
{
    const auto tolerance=cellClassificationTolerance(s,cell);
    const auto nx=s.planeNx[plane],ny=s.planeNy[plane],nz=s.planeNz[plane];
    const auto d=facePlaneDistance(s,plane,s.px[i],s.py[i],s.pz[i]);
    const auto back=(d+tolerance)/(nx*nx+ny*ny+nz*nz);
    auto x=s.px[i]-back*nx,y=s.py[i]-back*ny,z=s.pz[i]-back*nz;
    int next=relocationExitPlane(s,cell,x,y,z);
    if(next>=0 && closedRelocationFace(s.cellFaceKind[next]))
    {
        const auto cx=s.Cx[cell],cy=s.Cy[cell],cz=s.Cz[cell];
        GPU_OPERATOR_GEOMETRY fraction=0;
        const int begin=s.cellPlaneStart[cell],end=begin+s.cellPlaneCount[cell];
        for(int p=begin;p<end;++p)
        {
            if(!closedRelocationFace(s.cellFaceKind[p]))continue;
            const auto offset=facePlaneDistance(s,p,x,y,z);
            if(offset<=tolerance)continue;
            const auto interior=facePlaneDistance(s,p,cx,cy,cz);
            if(interior>=offset)continue;
            fraction=fmax(fraction,(offset+tolerance)/(offset-interior));
        }
        fraction=fmin(fraction,GPU_OPERATOR_G(1));
        x+=fraction*(cx-x);y+=fraction*(cy-y);z+=fraction*(cz-z);
        next=relocationExitPlane(s,cell,x,y,z);
    }
    if(!isfinite(x)||!isfinite(y)||!isfinite(z)||(next>=0 && closedRelocationFace(s.cellFaceKind[next])))
    {
        using namespace ugkp::diagnostics;
        recordFatal(s.diagnostics,makeRecord(Code::TrajectoryStalled,30711,0,0,EntityKind::Particle,i,
            s.cellFaceId[plane],d,tolerance));
        return -1;
    }
    s.px[i]=x;s.py[i]=y;s.pz[i]=z;
    return next;
}

__global__ void relocateMobileParticleCellsKernel(DeviceState* sp)
{
    DeviceState& s = *sp;
    if (!ugkp::diagnostics::blockMayProceed(s.diagnostics)) return;
    const int count = *s.particleCountDevice;
    for (int i = blockIdx.x*blockDim.x + threadIdx.x; i < count; i += blockDim.x*gridDim.x)
    {
        if (!s.pStatus[i] || s.pStuck[i]) continue;
        int cell = s.pCellId[i];
        for (int hop = 0; hop < s.nCells && cell >= 0 && cell < s.nCells; ++hop)
        {
            int plane = relocationExitPlane(s, cell, s.px[i], s.py[i], s.pz[i]);
            if (plane < 0) break;
            if (closedRelocationFace(s.cellFaceKind[plane]))
                plane = recoverSweptWallPosition(s,i,cell,plane);
            if (plane < 0 || s.cellFaceKind[plane] != 0) break;
            const int next = s.cellFaceNeighbor[plane];
            if (next < 0 || next == cell) break;
            cell = next;
        }
        s.pCellId[i] = cell;
    }
}
