// Included in ugkp::gpu after thermalProperty and thermalProduct.
template<class Table,class Real>
UGKP_THERMAL_HD inline Real thermalSegment(const Table* tables,Real a,Real b,CompensatedValue<Real> width,ThermalPropertyStatus& status){
    const Real rho0=thermalProperty(tables[0],a,0,status),rho1=thermalProperty(tables[0],b,0,status);
    const Real cp0=thermalProperty(tables[1],a,1,status),cp1=thermalProperty(tables[1],b,1,status);
    const Real aa=thermalProduct(rho0,cp0,status),ab=thermalProduct(rho0,cp1,status);
    const Real ba=thermalProduct(rho1,cp0,status),bb=thermalProduct(rho1,cp1,status);
    const Real weighted=2*aa+ab+ba+2*bb;
    if(width.low==0)return thermal::energyBalance::storageChange(width.high,weighted,Real(6));
    return thermal::energyBalance::storageChange(width,weighted,Real(6)).high;
}

template<class Table,class Real>
UGKP_THERMAL_HD inline Real thermalIntegralFromOffset(const Table* tables,const Real* knots,int count,
    Real anchor,Real initialOffset,Real offset,ThermalPropertyStatus& status,Real offsetLow=0){
    using Pair=CompensatedValue<Real>;
    const Pair initial{initialOffset,0},end{offset,offsetLow};
    if(initial.high==end.high&&end.low==0)return 0;
    const bool cooling=end.less(initial);
    auto start=cooling?end:initial;
    const auto upper=cooling?initial:end;
    Real startTemperature=start.shifted(anchor).high;
    CompensatedValue<Real> energy;
    for(int k=0;k<count;++k){
        const auto at=Pair{knots[k],0}.shifted(-anchor);
        if(start.less(at)&&at.less(upper)){
            energy.add(thermalSegment(tables,startTemperature,knots[k],at.minus(start),status));
            start=at;startTemperature=knots[k];
        }
    }
    energy.add(thermalSegment(tables,startTemperature,upper.shifted(anchor).high,upper.minus(start),status));
    return cooling?-energy.high:energy.high;
}

using CaloricScalar=decltype(ThermalPropertyStatus::temperature);
UGKP_THERMAL_HD inline CaloricScalar thermalSegment(const NativeCaloricTable* tables,CaloricScalar a,CaloricScalar b,
    ThermalPropertyStatus& status){
    return thermalSegment(tables,a,b,CompensatedValue<CaloricScalar>{b-a,0},status);
}

UGKP_THERMAL_HD inline CaloricScalar thermalIntegral(const NativeCaloricTable* tables,const CaloricScalar* knots,int count,
    CaloricScalar lower,CaloricScalar upper,ThermalPropertyStatus& status){
    using Real=CaloricScalar;
    // This entry point is also used with independently specified endpoints.
    if(lower==upper)return 0;
    const bool reverse=upper<lower;if(reverse){const Real t=lower;lower=upper;upper=t;}
    Real value=0,start=lower;
    for(int k=0;k<count;++k)if(knots[k]>lower&&knots[k]<upper){
        value+=thermalSegment(tables,start,knots[k],CompensatedValue<Real>{knots[k]-start,0},status);start=knots[k];
    }
    value+=thermalSegment(tables,start,upper,CompensatedValue<Real>{upper-start,0},status);
    return reverse?-value:value;
}

template<class Real>
struct ThermalCaloricSample {
    CompensatedValue<Real> density,cp;
};

template<class Table,class Real>
UGKP_THERMAL_HD inline ThermalCaloricSample<Real> sampleThermalCaloric(
    const Table* tables,CompensatedValue<Real> t,ThermalPropertyStatus& status){
    return {lookupSolidProperty(tables[0],t,0,status),lookupSolidProperty(tables[1],t,1,status)};
}

template<class Table,class Real>
UGKP_THERMAL_HD inline CompensatedValue<Real> thermalIntegralOffsetPair(
    const Table* tables,const Real* knots,int count,CompensatedValue<Real> anchor,CompensatedValue<Real> end,
    ThermalPropertyStatus& status,const ThermalCaloricSample<Real>* base=nullptr,
    const ThermalCaloricSample<Real>* trial=nullptr){
    using Pair=CompensatedValue<Real>;
    if(end.high==0 && end.low==0)return {};
    const bool cooling=end.less({});
    Pair start=cooling?end:Pair{},upper=cooling?Pair{}:end,total;
    auto at=anchor;at.add(start);
    if(base){
        const auto normalized=anchor.shifted(Real(0));
        if(anchor.high!=normalized.high || anchor.low!=normalized.low)base=nullptr;
    }
    const auto* lowerSample=cooling?trial:base;
    const auto* upperSample=cooling?base:trial;
    auto previous=lowerSample?*lowerSample:sampleThermalCaloric(tables,at,status);
    for(int k=0;k<=count;++k){
        auto next=k==count?upper:Pair{knots[k],0}.minus(anchor);
        if(k<count && !start.less(next))continue;
        const bool last=k==count || !next.less(upper);
        if(last)next=upper;
        at=anchor;at.add(next);
        const auto current=last && upperSample?*upperSample:sampleThermalCaloric(tables,at,status);
        const auto rho0=previous.density,cp0=previous.cp;
        const auto rho1=current.density,cp1=current.cp;
        // Exact integral of the product of two linear material laws on this span.
        auto weight=rho0.times(cp0).times(Real(2));
        weight.add(rho0.times(cp1));weight.add(rho1.times(cp0));
        weight.add(rho1.times(cp1).times(Real(2)));
        total.add(next.minus(start).times(weight).dividedBy({Real(6),0}));
        if(last)break;
        start=next;previous=current;
    }
    return cooling?Pair{}.minus(total):total;
}
