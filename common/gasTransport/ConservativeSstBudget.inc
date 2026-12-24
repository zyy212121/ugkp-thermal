template <class State>
__global__ void conservativeKFluxBudget(State *state, GPU_OPERATOR_TIME stepDt) {
  if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
  auto &s = *state;
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= s.nCells)
    return;
  const GPU_OPERATOR_REAL dt = GPU_OPERATOR_REAL(ugkwp::gasCellTimeStep(s, c, stepDt));

  auto &d = s.gasBoundaryLayerModel.conservative;
  GPU_OPERATOR_REAL oldVolume = s.V[c], newVolume = s.V[c];
  const bool moving = ugkwp::gasMovingGeometry(s);
  if (moving) {
    bool available = false;
    if (!ugkwp::gasGeometryCellVolumes(s, c, dt, oldVolume, newVolume,
                                       &available))
      return;
  }
  GPU_OPERATOR_REAL outgoing = 0, div = 0;
  for (int j = 0; j < s.cellPlaneCount[c]; ++j) {
    int f = s.cellFaceId[s.cellPlaneStart[c] + j];
    GPU_OPERATOR_REAL sign = s.faceOwner[f] == c ? 1 : -1;
    outgoing += fmax(GPU_OPERATOR_R(0), sign * s.sstPhiRhoK[f]);
    GPU_OPERATOR_REAL volumeFlux = GPU_OPERATOR_REAL(s.gasPhiRho[f]) / GPU_OPERATOR_REAL(sstFaceDensity(s, f));
    if (moving) {
      ugkwp::GasFaceFrame<GPU_OPERATOR_REAL> frame;
      bool available = false;
      if (!ugkwp::gasGeometryFaceFrame(s, f, dt, frame, &available))
        return;
      volumeFlux += frame.meshVolumeRate;
    }
    div += sign * volumeFlux / oldVolume;
  }


  GPU_OPERATOR_REAL source = 0, omegaSource = 0;
  if (!sstSourcesForCell(s, c, GPU_OPERATOR_REAL(div), source, omegaSource))
    return;
  d.sourceK[c] = source;
  d.sourceOmega[c] = omegaSource;
  GPU_OPERATOR_REAL available =
      (GPU_OPERATOR_REAL(s.rhoK[c]) - GPU_OPERATOR_REAL(s.rho[c]) * s.sstKMin + dt * source) * oldVolume;
  // Preserve the established 8ODE explicit reserve, only on overdraft.
  d.kFluxScale[c] = ugkwp::transport::fraction(available, dt*outgoing, GPU_OPERATOR_R(.999), false);
}
template <class State>
__global__ void applyConservativeKFluxBudget(State *state) {
  if(!ugkp::diagnostics::blockMayProceed(state->diagnostics))return;
  auto &s = *state;
  int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= s.nFaces)
    return;
  s.sstPhiRhoK[f]=ugkwp::transport::directedFlux(s.sstPhiRhoK[f],
      s.faceOwner[f],coupledFaceNeighbour(s,f),s.gasBoundaryLayerModel.conservative.kFluxScale);
}
