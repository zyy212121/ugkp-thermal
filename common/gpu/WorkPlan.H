#pragma once


namespace ugkp { namespace gpu {
struct WorkPlan {
    int cellBlockThreads=128,faceBlockThreads=128;
    int particleBlockThreads=128,reductionBlockThreads=128;
    int sparseBlockThreads=128,radiationBlockThreads=128;
    int thermalBlockThreads=128,materialBlockThreads=128;
    int coldWallBlockThreads=128;
    // The particle-solid contact kernel runs one block per solid boundary cell,
    // so its grid is fixed by the mesh and cannot grow with the parcel count.
    // Its block therefore has to carry the occupancy on its own, and the number
    // of batches per face sets how often the block stalls on the single-thread
    // list walk. The kernel is declared __launch_bounds__(512,1), which fits it
    // into 128 registers per thread (65536/512) and one resident block per
    // multiprocessor; at 512 the ~310 parcels of a face take about five rounds
    // instead of ten, and the measured wall time is 27% lower than at 256.
    int contactBlockThreads=512;
    int boundaryFaceLevel=1;
    bool operator==(const WorkPlan& b) const {
        return cellBlockThreads==b.cellBlockThreads && faceBlockThreads==b.faceBlockThreads
            && particleBlockThreads==b.particleBlockThreads && reductionBlockThreads==b.reductionBlockThreads
            && sparseBlockThreads==b.sparseBlockThreads && radiationBlockThreads==b.radiationBlockThreads
            && thermalBlockThreads==b.thermalBlockThreads && materialBlockThreads==b.materialBlockThreads
            && coldWallBlockThreads==b.coldWallBlockThreads
            && contactBlockThreads==b.contactBlockThreads
            && boundaryFaceLevel==b.boundaryFaceLevel;
    }
};
inline WorkPlan& workPlan() { static WorkPlan value; return value; }
}}
