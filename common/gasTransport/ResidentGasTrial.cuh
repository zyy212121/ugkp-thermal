#pragma once

#include "gasTransport/ResidentWallHistory.inl"
struct SharedGasTrialPolicy
{
    static int beginInterval(DeviceState* s)
    {
        if (!s->gasSpeciesUploaded) {
            setLastErrorText("mixture advance requires initialized species state");
            return 1;
        }
        return s->gasModelPoisoned;
    }
    static int begin(DeviceState* s) { return s->gasModelPoisoned?1:0; }
    static bool sourceRecoveryRequired(const DeviceState* s)
    {
        return residentSourceRecoveryRequired(s);
    }
    static int applySources(DeviceState* s,double dt,bool nativeRefinement=false)
    {
        return applyResidentGasBodyForce(s,dt,nativeRefinement);
    }
    static int validate(DeviceState* s,bool=false)
    {
        if(s->gasModelPoisoned)return 1;
        const auto error=ugkwp::enqueueGasStatusCheck(s->gasSpecies.cellStatus,s->nCells,
            s->gasSpecies.faceStatus,s->nFaces,s->diagnostics,s->gasStatusFirstUnavailable,
            2509,23,s->gasCaptureStream);
        if(error!=cudaSuccess){setLastError("check shared gas stage status",error);return 1;}
        return 0;
    }
    static int complete(DeviceState* s)
    {

        if(s->advanceRecording)return 0;

        const auto error=s->diagnosticOwner
            ?s->diagnosticOwner->observeCompletedWork(s->gasCaptureStream)
            :cudaStreamSynchronize(s->gasCaptureStream);
        if(error!=cudaSuccess){setLastError("complete shared gas stage",error);return 1;}
        if(s->diagnosticOwner&&s->diagnosticOwner->dispatchPending())return 1;
        return s->gasModelPoisoned?1:0;
    }
    static int commit(DeviceState* s) { return s->gasModelPoisoned?1:0; }
    static int commitInterval(DeviceState* s) {
        if(s->gasModelPoisoned)return 1;
        if(s->gasBoundaryLayer.enabled&&s->gasBoundaryLayerModel.acceptedHistory){
            commitAcceptedWallHistory<<<(s->gasBoundaryLayer.count+s->fixedFaceBlockThreads-1)/s->fixedFaceBlockThreads,s->fixedFaceBlockThreads,0,s->gasCaptureStream>>>(s->deviceState);
            const auto error=cudaGetLastError();if(error!=cudaSuccess){setLastError("commit accepted wall history",error);return 1;}
        }
        return 0;
    }
    static const GpuReal* stageVolumes(DeviceState* s,bool) { return s->V; }
};
