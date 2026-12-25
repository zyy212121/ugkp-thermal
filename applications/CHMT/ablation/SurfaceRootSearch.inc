template<bool Track=false,class Evaluation,class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool bisectFeasibleSurfaceImpl(const SurfacePhysicsInput& in, const PhysicsConfig& p,
    const PhysicsConfig& trialPhysics,const MaterialPrimitive& material, EnergyReal lo, EnergyReal hi,
    SurfacePhysicsResult left, SurfacePhysicsResult right, SurfacePhysicsResult& out,SurfaceRootTrace* trace=nullptr,bool* numericalFailure=nullptr,
    const Team& team=Team{}) {
    if ((left.thermalResidual>0)==(right.thermalResidual>0)
        && left.thermalResidual!=0 && right.thermalResidual!=0) return false;
    if (left.thermalResidual==0) { out=left; return true; }
    if (right.thermalResidual==0) { out=right; return true; }
    SurfaceBracketStep<EnergyReal> bracket;
    for (int iteration=0; iteration<p.numerics.surface.thermalMaximumIterations; ++iteration) {
        const EnergyReal middle=EnergyReal(.5)*(lo+hi);
        constexpr bool interpolate=HasSurfaceTemperatureOffset<Evaluation>::value;
        EnergyReal T=interpolate?bracket.trial(lo,hi,left.thermalResidual,right.thermalResidual,middle):middle;
        SurfacePhysicsResult candidate;
        if(Track){trace->attempted=T;trace->hasAttempt=true;}
        bool valid=false;
        for(;;){
            valid=Evaluation::evaluate(in,trialPhysics,material,T,false,candidate,numericalFailure);
            if(valid||T==middle)break;
            T=middle;
            if(Track)trace->attempted=T;
        }
        if(!valid)return false;
        if(Track){trace->completedState=candidate;trace->hasCompleted=true;}
        const EnergyReal fluxTolerance=surfaceThermalFluxTolerance(in,p,candidate);
        const EnergyReal temperatureTolerance=surfaceRootTemperatureTolerance(p,T);
        if (std::abs(candidate.thermalResidual)<=fluxTolerance
            && (hi-lo<=temperatureTolerance || candidate.thermalResidual==0)) {
            out=candidate; return true;
        }
        if (T==lo || T==hi || iteration+1==p.numerics.surface.thermalMaximumIterations) {
            if constexpr(HasSurfaceTemperatureOffset<Evaluation>::value){
                if(T==lo||T==hi){
                    if(std::abs(left.thermalResidual)<std::abs(candidate.thermalResidual))candidate=left;
                    if(std::abs(right.thermalResidual)<std::abs(candidate.thermalResidual))candidate=right;
                    if(hi-lo<=temperatureTolerance&&std::abs(candidate.thermalResidual)<=surfaceThermalFluxTolerance(in,p,candidate)){
                        out=candidate;return true;
                    }
                }
                if((T==lo||T==hi)&&Evaluation::supportsOffset(p)){
                    auto evaluate=[&](auto value,SurfacePhysicsResult& result){
                        return Evaluation::evaluateOffset(in,trialPhysics,material,value,result,numericalFailure);
                    };
                    auto tolerance=[&](const SurfacePhysicsResult& result){return surfaceThermalFluxTolerance(in,p,result);};
                    bool converged=false;
                    if(!refineSurfaceRootOffset(lo,hi,left.thermalResidual,temperatureTolerance,
                        p.numerics.surface.thermalMaximumIterations-iteration-1,converged,candidate,evaluate,tolerance))return false;
                    if(Track){trace->completedState=candidate;trace->hasCompleted=true;}
                    if(converged){out=candidate;return true;}
                }
            }
            if(team.leader())reportPhysicsWarning(p,ugkp::diagnostics::Code::AccuracyResidual,3804,
                candidate.thermalResidual,surfaceThermalFluxTolerance(in,p,candidate));
            out=candidate;return true;
        }
        if ((candidate.thermalResidual>0)==(left.thermalResidual>0)) { lo=T; left=candidate; }
        else { hi=T; right=candidate; }
    }
    return false;
}
template<bool Track=false,class Evaluation,class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool findFeasibleSurfaceRootImpl(const SurfacePhysicsInput& in, const PhysicsConfig& p,
    const PhysicsConfig& trialPhysics,
    const MaterialPrimitive& material, EnergyReal lo, EnergyReal hi, SurfacePhysicsResult& out,SurfaceRootTrace* trace=nullptr,bool* numericalFailure=nullptr,
    const Team& team=Team{}) {
    if (!(hi>lo)) return false;
    const EnergyReal preferred=maxValue(lo,minValue(hi,material.temperature));
    bool configured=false;
    if(team.leader())configured=surfaceTemperatureConfiguration(in,p);
    if(!team.broadcast(configured))return false;
    auto trialInput=in;trialInput.wallContext.failureStatus=nullptr;
    SurfacePhysicsResult seed;
    if(Track){trace->attempted=preferred;trace->hasAttempt=true;}
    const bool seedValid=Evaluation::evaluate(trialInput,trialPhysics,material,preferred,false,seed,numericalFailure);
    const bool seedNumerical=seedValid&&numericalFailure&&*numericalFailure;
    if(Track&&seedValid){trace->completedState=seed;trace->hasCompleted=true;}

    const EnergyReal seedTolerance=std::numeric_limits<EnergyReal>::epsilon()*surfaceThermalFluxTolerance(in,p,seed);
    if(seedValid&&(seed.thermalResidual==0||std::abs(seed.thermalResidual)<=seedTolerance)){
        out=seed;return true;
    }
    SurfacePhysicsResult last=seed;bool hasValid=seedValid;

    for (int subdivisions=p.numerics.surface.initialSubdivisions; subdivisions>0 && subdivisions<=p.numerics.surface.maximumSubdivisions;) {
        SurfacePhysicsResult previous;
        EnergyReal previousT=lo;
        bool previousValid=false;
        for (int i=0; i<=subdivisions; ++i) {
            const EnergyReal gridT=lo+(hi-lo)*static_cast<EnergyReal>(i)/subdivisions;
            const bool insert=i>0 && preferred>lo+(hi-lo)*(i-1)/subdivisions && preferred<gridT;
            for (int part=0; part<(insert ? 2 : 1); ++part) {
                const EnergyReal T=insert && part==0 ? preferred : gridT;
                SurfacePhysicsResult current;
                if(Track){trace->attempted=T;trace->hasAttempt=true;}
                bool valid=seedValid;
                if(seedValid&&T==preferred){
                    if(numericalFailure)*numericalFailure=seedNumerical;
                    current=seed;
                }else valid=Evaluation::evaluate(trialInput,trialPhysics,material,T,false,current,numericalFailure);
                if(!valid){previousValid=false;continue;}
                last=current;hasValid=true;
                if(Track){trace->completedState=current;trace->hasCompleted=true;}
                if (current.thermalResidual==0) { out=current; return true; }
                if (valid && previousValid
                    && (current.thermalResidual>0)!=(previous.thermalResidual>0)) {
                    SurfacePhysicsResult root;
                    if(!bisectFeasibleSurfaceImpl<Track,Evaluation>(trialInput,p,trialPhysics,material,previousT,T,previous,current,root,trace,numericalFailure,team)){
                        if(team.broadcast(ugkp::diagnostics::hasFatal(p.diagnostics)))return false;
                        previousValid=false;continue;}
                    out=root;return true;
                }
                previousValid=valid;
                if (valid) { previous=current; previousT=T; }
            }
        }
        const long long nextSubdivisions=static_cast<long long>(subdivisions)*p.numerics.surface.subdivisionGrowth;

        if(nextSubdivisions<=subdivisions || nextSubdivisions>p.numerics.surface.maximumSubdivisions)break;
        subdivisions=static_cast<int>(nextSubdivisions);
    }
    if(!hasValid){

        SurfacePhysicsResult failed;
        if(!Evaluation::evaluate(in,team.leader()?p:trialPhysics,material,preferred,false,failed,numericalFailure)){
            if(team.leader()&&!ugkp::diagnostics::hasFatal(p.diagnostics))interfaceFailure(p,3860,preferred);
            return false;
        }
        return false;
    }

    if(team.leader())reportPhysicsWarning(p,ugkp::diagnostics::Code::AccuracyResidual,3831,last.thermalResidual,0);
    out=last;return true;
}

template<bool Track=false,class Evaluation,class Team=ugkwp::gaswall::detail::SerialWallTeam>
CHMT_HD inline bool findFeasibleSurfaceRoot(const SurfacePhysicsInput& in,const PhysicsConfig& p,
    const MaterialPrimitive& material,EnergyReal lo,EnergyReal hi,SurfacePhysicsResult& out,
    SurfaceRootTrace* trace=nullptr,bool* numericalFailure=nullptr,const Team& team=Team{}) {
    auto trialPhysics=p;
    trialPhysics.diagnostics=nullptr;trialPhysics.tolerances.diagnostics=nullptr;
    return findFeasibleSurfaceRootImpl<Track,Evaluation>(in,p,trialPhysics,material,
        lo,hi,out,trace,numericalFailure,team);
}
