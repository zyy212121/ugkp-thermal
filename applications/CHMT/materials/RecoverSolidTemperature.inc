template<bool Terminal=false,class OutputReal=PhysicalReal>
CHMT_HD inline bool recoverSolid(const SolidQ& q,const PhysicsConfig& p,OutputReal& out,DeviceStatus* status,int index,bool* numericalFailure=nullptr) {
    if(numericalFailure)*numericalFailure=true;
    if((!finite(q.energy)||!finite(q.porosity)))return failStatus(status,ErrorCode::InvalidInput,index,q.porosity,ErrorLocation::Cell);
    SolidEndpointEnergy energy(p,q);
    PhysicalReal mass=0;EnergyReal lo=0,hi=std::numeric_limits<EnergyReal>::max();
    for(int r=0;r<Nr;++r)if((!finite(q.progress[r])||q.progress[r]<0))return failStatus(status,ErrorCode::Inventory,index,q.progress[r],ErrorLocation::Cell);
    for(int c=0;c<Nc;++c){
        PhysicalReal m=q.condensed[c];if((!finite(m)||m<0))return failStatus(status,ErrorCode::Inventory,index,m,ErrorLocation::Cell);
        if(m==0)continue;
        if((!validCondensed(p.condensed[c])))return failStatus(status,ErrorCode::PropertyRange,index,c,ErrorLocation::Cell);
        const auto& t=p.condensed[c];mass+=m;energy.addCondensed(m,t);lo=maxValue(lo,EnergyReal(t.Tmin));hi=minValue(hi,EnergyReal(t.Tmax));
    }
    for(int s=0;s<Ns;++s){
        PhysicalReal m=q.pore[s];if((!finite(m)||m<0))return failStatus(status,ErrorCode::Inventory,index,m,ErrorLocation::Cell);
        if(m==0)continue;
        if((!validSpecies(p.species[s]))){if(numericalFailure)*numericalFailure=p.species[s].model==ugkwp::SpeciesThermoModel::LinearCp||p.species[s].model==ugkwp::SpeciesThermoModel::NASA7;return failStatus(status,ErrorCode::PropertyRange,index,s,ErrorLocation::Cell);}
        const auto& t=p.species[s];
        if(!finite(t.R)||!(t.R>ugkwp::universalGasConstant<EnergyReal>()/std::numeric_limits<EnergyReal>::max())){
            materialInversionFailure(p.diagnostics,3839,ugkwp::ThermoStatus::NonFiniteInput,q.energy,t.R);
            return failStatus(status,ErrorCode::PropertyRange,index,s,ErrorLocation::Cell);
        }
        mass+=m;energy.addPore(m,t);lo=maxValue(lo,EnergyReal(t.Tmin));hi=minValue(hi,EnergyReal(t.Tmax));
    }
    MaterialTemperature T;
    if(!(mass>0)||!invertEndpointTemperature(energy,q.energy,lo,hi,p.tolerances,T,
        p.diagnostics,p.numerics.thermoMaximumIterations)){
        if(numericalFailure)*numericalFailure=false;
        return failStatus(status,ErrorCode::PropertyRange,index,q.energy,ErrorLocation::Cell);
    }
    if constexpr(std::is_same_v<OutputReal,MaterialTemperature>)out=T;
    else if constexpr(std::numeric_limits<OutputReal>::digits>std::numeric_limits<EnergyReal>::digits)
        out=OutputReal(T.high)+OutputReal(T.low);
    else out=T.high;
    return true;
}
template<class OutputReal>
CHMT_HD inline bool recoverSolid(const SolidQ& q,const PhysicsConfig& p,OutputReal& out) { return recoverSolid(q,p,out,nullptr,-1); }
