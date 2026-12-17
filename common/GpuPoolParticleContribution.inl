



    const GPU_OPERATOR_REAL m = clampMin(finiteOr(ugkp::particleMass(s,i), GPU_POOL_MASS_FALLBACK), GPU_OPERATOR_R(0.0));
    const GPU_OPERATOR_REAL ux = finiteOr(s.pux[i], GPU_OPERATOR_R(0.0));
    const GPU_OPERATOR_REAL uy = finiteOr(s.puy[i], GPU_OPERATOR_R(0.0));
    const GPU_OPERATOR_REAL uz = finiteOr(s.puz[i], GPU_OPERATOR_R(0.0));
    GPU_POOL_LOAD_LATE_THETA()
    const GPU_OPERATOR_REAL specificEnergy =
        GPU_OPERATOR_R(0.5)*sqr3(ux, uy, uz) + GPU_OPERATOR_R(1.5)*theta;
