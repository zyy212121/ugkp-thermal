// Included in namespace chmt after the precision-specific tolerance policy.
struct ScalarMaterialEndpoint {
    static constexpr bool keepLow=false;
    const MaterialEnergyEvaluator& energy;
    CHMT_HD bool affineRoot(EnergyReal,MaterialTemperature&) const {return false;}
    CHMT_HD ugkwp::ThermoStatus evaluate(MaterialTemperature t,EnergyReal target,bool quiet,
        EnergyReal& value,EnergyReal& residual,EnergyReal& capacity) const {
        auto model=energy;
        if(quiet)model.thermo.diagnostics=nullptr;
        const auto status=model(t.high,value,capacity);
        residual=value-target;
        return status;
    }
};

template<class Equation>
CHMT_HD inline bool invertEndpointTemperature(const Equation& equation,EnergyReal target,
    EnergyReal lo,EnergyReal hi,const Tolerances& tol,MaterialTemperature& temperature,
    ugkp::diagnostics::DeviceContext* diagnostics,int maximumIterations) {
    using namespace ugkp::diagnostics;
    using Status=ugkwp::ThermoStatus;
    using Pair=MaterialTemperature;
    const auto midpoint=[](Pair left,Pair right){
        if constexpr(Equation::keepLow){left.add(right.minus(left).times(EnergyReal(.5)));return left;}
        else return Pair{left.high+(right.high-left.high)*EnergyReal(.5),0};
    };
    Pair left{lo,0},right{hi,0},candidate{};
    bool bracket=false;
    if(!equation.affineRoot(target,candidate)){
        EnergyReal lowerEnergy=0,upperEnergy=0,capacity=0,lower=0,upper=0;
        const bool endpoints=finite(lo)&&finite(hi)&&hi>lo
            &&equation.evaluate(left,target,true,lowerEnergy,lower,capacity)==Status::Success
            &&equation.evaluate(right,target,true,upperEnergy,upper,capacity)==Status::Success;
        bracket=endpoints&&((lower<=0&&upper>=0)||(lowerEnergy==target&&upperEnergy==target));
        candidate=bracket?midpoint(left,right):left;
    }
    const EnergyReal energyTolerance=materialInversionEnergyTolerance(tol,target);
    for(int iteration=0;;++iteration){
        EnergyReal value=0,residual=0,capacity=0;
        const auto status=equation.evaluate(candidate,target,false,value,residual,capacity);
        if(status!=Status::Success)return materialInversionFailure(diagnostics,3839,status,target,candidate.high);
        const bool usable=finite(residual)&&!(capacity<1&&absValue(residual)>std::numeric_limits<EnergyReal>::max()*capacity);
        const EnergyReal correction=usable?residual/capacity:std::numeric_limits<EnergyReal>::infinity();
        if(value==target){
            const EnergyReal scale=capacity*candidate.high;
            if(finite(scale)&&scale!=0&&value+scale==value){
                // The conserved scalar cannot distinguish temperatures at this energy reference.
                recordWarning(diagnostics,makeRecord(Code::AccuracyResidual,3855,38,0,EntityKind::None,-1,-1,scale,value,candidate.high,Quantity::InternalEnergy));
                break;
            }
        }
        if(absValue(residual)<=energyTolerance
            &&absValue(correction)<=materialInversionTemperatureTolerance(tol,candidate.high))break;
        if(bracket){if(residual<0)left=candidate;else right=candidate;}
        Pair next{};
        if constexpr(Equation::keepLow){
            next=finite(correction)?candidate.shifted(-correction):Pair{-correction,0};
        }else next.high=candidate.high-correction;
        if(bracket&&(!finite(next.high)||!left.less(next)||!next.less(right)))next=midpoint(left,right);
        if(!finite(next.high))return materialInversionFailure(diagnostics,3853,Status::NonFiniteInput,target,next.high);
        if(iteration+1>=maximumIterations||(next.high==candidate.high&&next.low==candidate.low)){
            recordWarning(diagnostics,makeRecord(Code::AccuracyResidual,3849,38,0,EntityKind::None,-1,-1,residual,energyTolerance,candidate.high,Quantity::InternalEnergy));
            break;
        }
        candidate=next;
    }
    if(candidate.less({lo,0})||Pair{hi,0}.less(candidate))
        recordWarning(diagnostics,makeRecord(Code::AccuracyResidual,3821,38,0,EntityKind::None,-1,-1,candidate.high,candidate.less({lo,0})?lo:hi,0,Quantity::Temperature));
    temperature=candidate;return true;
}

template<bool Terminal=false,class Output=PhysicalReal>
CHMT_HD inline bool invertMaterialEnergy(const MaterialEnergyEvaluator& energy,EnergyReal target,
    EnergyReal lo,EnergyReal hi,const Tolerances& tol,Output& temperature,
    ugkp::diagnostics::DeviceContext* diagnostics=nullptr,int maximumIterations=100) {
    MaterialTemperature result;
    if(!invertEndpointTemperature(ScalarMaterialEndpoint{energy},target,lo,hi,tol,result,diagnostics,maximumIterations))return false;
    temperature=result.high;return true;
}
