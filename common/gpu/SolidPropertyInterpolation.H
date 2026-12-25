// Included after the native solid table and diagnostic types. Both field
// representations select the same segment and obey the same table bounds.
template<class Real>
UGKP_THERMAL_HD inline CompensatedValue<Real> thermalCoordinateParts(Real v){return {v,0};}
template<class Real>
UGKP_THERMAL_HD inline CompensatedValue<Real> thermalCoordinateParts(CompensatedValue<Real> v){return v;}

template<class Real>
UGKP_THERMAL_HD inline Real interpolateSolidProperty(Real t,Real x0,Real x1,Real y0,Real y1){
    const Real width=x1-x0;
    const Real scale=std::isfinite(width)?Real(1):std::fmax(std::fabs(x0),std::fabs(x1));
    const Real fraction=std::isfinite(width)?(t-x0)/width:(t/scale-x0/scale)/(x1/scale-x0/scale);
    return fraction<=Real(0.5)?y0+fraction*(y1-y0):y1+(Real(1)-fraction)*(y0-y1);
}

template<class Real>
UGKP_THERMAL_HD inline CompensatedValue<Real> interpolateSolidProperty(
    CompensatedValue<Real> t,Real x0,Real x1,Real y0,Real y1){
    using Pair=CompensatedValue<Real>;
    if(!std::isfinite(x1-x0)){
        const Real scale=std::fmax(std::fabs(x0),std::fabs(x1));
        t=t.dividedBy({scale,0});x0/=scale;x1/=scale;
    }
    const auto width=Pair{x1,0}.shifted(-x0);
    if(y0==y1)return {y0,0};
    const auto fraction=t.shifted(-x0).dividedBy(width);
    const auto delta=Pair{y1,0}.shifted(-y0);
    if(fraction.less({Real(0.5),0}))return delta.times(fraction).shifted(y0);
    return delta.times(t.shifted(-x1).dividedBy(width)).shifted(y1);
}

template<class Table,class Value>
UGKP_THERMAL_HD inline Value lookupSolidProperty(const Table& table,Value input,int property,ThermalPropertyStatus& status,int* segment=nullptr){
    using Real=decltype(table.constantValue);
    if(status.error!=ThermalPropertyError::None)return {};
    const auto t=thermalCoordinateParts(input);
    if(!std::isfinite(t.high)||!std::isfinite(t.low)||t.less({0,0})){
        status.error=ThermalPropertyError::Temperature;status.property=property;status.temperature=t.high;return {};
    }
    Value result{table.constantValue};
    if(!table.constant){
        const auto* x=table.temperatures;const auto* y=table.values;const int n=table.count;
        const bool below=t.less({x[0],0}),above=CompensatedValue<Real>{x[n-1],0}.less(t);
        if((below||above)&&table.clamp)result=Value{below?y[0]:y[n-1]};
        else if(t.high==x[n-1]&&t.low==0)result=Value{y[n-1]};
        else{
            if(below||above)status.extrapolated|=1u<<property;
            int first=0,count=n;
            while(count){
                const int step=count/2,middle=first+step;
                if(t.less({x[middle],0}))count=step;
                else{first=middle+1;count-=step+1;}
            }
            const int lower=first<1?0:(first>=n?n-2:first-1);
            if(segment)*segment=lower;
            result=t.high==x[lower]&&t.low==0?Value{y[lower]}:
                interpolateSolidProperty(input,x[lower],x[lower+1],y[lower],y[lower+1]);
        }
    }
    const auto value=thermalCoordinateParts(result);
    if(!std::isfinite(value.high)||!std::isfinite(value.low)||
        (!table.allowNonpositive&&!CompensatedValue<Real>{}.less(value))){
        status.error=ThermalPropertyError::Value;status.property=property;status.temperature=t.high;status.value=value.high;
    }
    return result;
}

template<class Table>
UGKP_THERMAL_HD inline FixedGradientFace::Pair predictGradientConductivity(
    const Table& table,int segment,const FixedGradientFace& wall,FixedGradientFace::Pair k){
    using Pair=FixedGradientFace::Pair;
    if(segment<0||!(k.high>0)||!(wall.appliedConductivity.high>0))return k;
    const auto* x=table.temperatures+segment;
    const auto* y=table.values+segment;
    const auto inside=[&](Pair t){return !t.less({x[0],0})&&!Pair{x[1],0}.less(t);};
    if(!inside(wall.temperature)||!inside(wall.previousTemperature)||!(x[1]>x[0]))return k;
    const auto slope=(y[1]-y[0])/(x[1]-x[0]);
    const auto jump=wall.temperatureJump;
    const auto a=jump.high*slope;
    if(!(std::fabs(a)<k.high)||a==0)return k;
    const auto b=k.high+a;
    const auto c=k.minus(wall.appliedConductivity).times(jump).high;
    const auto discriminant=b*b-GpuReal(4)*slope*c;
    if(!(discriminant>0)||c==0)return k;
    const auto correction=-GpuReal(2)*c/(b+std::sqrt(discriminant));
    const auto next=wall.temperature.shifted(correction);
    if(!std::isfinite(correction)||!inside(next)||!(next.high>0))return k;
    const auto trial=interpolateSolidProperty(next,x[0],x[1],y[0],y[1]);
    const auto nextJump=jump.shifted(correction);
    if(!(std::fabs(slope*nextJump.high)<trial.high))return k;
    const auto imposed=jump.times(wall.appliedConductivity);
    return std::fabs(nextJump.times(trial).minus(imposed).high)<std::fabs(c)?trial:k;
}

template<class Table>
UGKP_THERMAL_HD inline bool recoverCoolingSurface(const Table& table,FixedGradientFace& wall){
    using Pair=FixedGradientFace::Pair;
    const Pair zero{},cell=wall.temperature.minus(wall.temperatureJump);
    if(table.constant||!wall.temperature.less(zero)||!wall.temperatureJump.less(zero)
        ||!zero.less(cell)||!zero.less(wall.appliedConductivity)||!std::isfinite(cell.high))return false;
    const auto imposed=wall.temperatureJump.times(wall.appliedConductivity);
    if(!std::isfinite(imposed.high))return false;
    ThermalPropertyStatus status{};
    const auto cold=lookupSolidProperty(table,zero,2,status);
    if(status.error!=ThermalPropertyError::None||!cell.times(cold).times(GpuReal(-1)).less(imposed))
        return false;
    Pair lower{},upper=cell;
    for(int i=0;i<2*std::numeric_limits<GpuReal>::digits;++i){
        auto trial=lower;
        trial.add(upper.minus(lower).times(GpuReal(0.5)));
        if(!lower.less(trial)||!trial.less(upper))break;
        const auto k=lookupSolidProperty(table,trial,2,status);
        if(status.error!=ThermalPropertyError::None)return false;
        if(trial.minus(cell).times(k).less(imposed))lower=trial;
        else upper=trial;
    }
    wall.temperature=upper;
    return true;
}

template<class Table>
UGKP_THERMAL_HD inline auto thermalProperty(const Table& table,decltype(table.constantValue) t,int property,ThermalPropertyStatus& status){
    return lookupSolidProperty(table,t,property,status);
}
