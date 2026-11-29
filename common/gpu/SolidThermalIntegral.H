// Included in ugkp::gpu after thermalProperty and thermalProduct.
template<class Table,class Real>
UGKP_THERMAL_HD inline Real thermalSegment(const Table* tables,Real a,Real b,Real width,ThermalPropertyStatus& status){
    const Real rho0=thermalProperty(tables[0],a,0,status),rho1=thermalProperty(tables[0],b,0,status);
    const Real cp0=thermalProperty(tables[1],a,1,status),cp1=thermalProperty(tables[1],b,1,status);
    const Real aa=thermalProduct(rho0,cp0,status),ab=thermalProduct(rho0,cp1,status);
    const Real ba=thermalProduct(rho1,cp0,status),bb=thermalProduct(rho1,cp1,status);
    return thermal::energyBalance::storageChange(width,2*aa+ab+ba+2*bb,Real(6));
}

template<class Table,class Real>
UGKP_THERMAL_HD inline Real thermalIntegralFromOffset(const Table* tables,const Real* knots,int count,
    Real anchor,Real initialOffset,Real offset,ThermalPropertyStatus& status){
    if(offset==initialOffset)return 0;
    const bool cooling=offset<initialOffset;
    const Real lower=cooling?offset:initialOffset,upper=cooling?initialOffset:offset;
    Real start=lower,startTemperature=anchor+lower,value=0;
    for(int k=0;k<count;++k){
        const Real at=knots[k]-anchor;
        if(at>start&&at<upper){
            value+=thermalSegment(tables,startTemperature,knots[k],at-start,status);
            start=at;startTemperature=knots[k];
        }
    }
    const Real endTemperature=anchor+upper;
    value+=thermalSegment(tables,startTemperature,endTemperature,upper-start,status);
    return cooling?-value:value;
}

using CaloricScalar=decltype(ThermalPropertyStatus::temperature);
UGKP_THERMAL_HD inline CaloricScalar thermalSegment(const NativeCaloricTable* tables,CaloricScalar a,CaloricScalar b,
    ThermalPropertyStatus& status){
    return thermalSegment(tables,a,b,b-a,status);
}

UGKP_THERMAL_HD inline CaloricScalar thermalIntegral(const NativeCaloricTable* tables,const CaloricScalar* knots,int count,
    CaloricScalar lower,CaloricScalar upper,ThermalPropertyStatus& status){
    using Real=CaloricScalar;
    // This entry point is also used with independently specified endpoints.
    if(lower==upper)return 0;
    const bool reverse=upper<lower;if(reverse){const Real t=lower;lower=upper;upper=t;}
    Real value=0,start=lower;
    for(int k=0;k<count;++k)if(knots[k]>lower&&knots[k]<upper){
        value+=thermalSegment(tables,start,knots[k],knots[k]-start,status);start=knots[k];
    }
    value+=thermalSegment(tables,start,upper,upper-start,status);
    return reverse?-value:value;
}
