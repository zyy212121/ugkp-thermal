// Included in ugkp::gpu with the precision-specific material table.
template<class Table,class Real>
UGKP_THERMAL_HD inline ThermalPropertyResult thermalIncrementProperties(const Table* tables,const Real* knots,int count,
    Real anchor,Real initialOffset,Real offset,Real previousOffset,unsigned fields){
    ThermalPropertyResult result;
    const Real temperature=anchor+offset;
    if(fields&ThermalCapacity){
        const Real rho=thermalProperty(tables[0],temperature,0,result.status);
        const Real cp=thermalProperty(tables[1],temperature,1,result.status);
        result.capacity=thermalProduct(rho,cp,result.status);
    }
    if(fields&ThermalConductivity)result.conductivity=thermalProperty(tables[2],temperature,2,result.status);
    if(fields&ThermalEnergy)result.energy=thermalIntegralFromOffset(tables,knots,count,anchor,initialOffset,offset,result.status);
    if(fields&ThermalTemperatureChange){
        const Real scale=std::fmax(Real(1),std::fmax(std::fabs(temperature),std::fabs(anchor+previousOffset)));
        result.temperatureChanged=offset!=previousOffset;
        result.relativeChange=std::fabs(offset-previousOffset)/scale;
    }
    return result;
}

template<class Real>
UGKP_THERMAL_HD inline Real prescribedHeatFluxChange(Real conductivity,Real applied,Real gradient,Real prescribed){
    // The imposed gradient was formed with 'applied'. Only the change of the
    // constitutive coefficient changes its heat flux at this fixed gradient.
    const Real scale=std::fmax(Real(1),std::fmax(std::fabs(prescribed),std::fabs(conductivity*gradient)));
    return std::fabs((conductivity-applied)*gradient)/scale;
}
