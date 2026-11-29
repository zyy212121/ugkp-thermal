#ifndef UGKP_GPU_SOLID_THERMAL_MATH_H
#define UGKP_GPU_SOLID_THERMAL_MATH_H
#include <cmath>
#include "../thermal/SolidEnergyBalance.H"
#include "CompensatedArithmetic.H"
#include "../GpuPrecisionTypes.H"
#ifdef __CUDACC__
#define UGKP_THERMAL_HD __host__ __device__
#else
#define UGKP_THERMAL_HD
#endif
namespace ugkp { namespace gpu {
struct ThermalPropertyTable {
    bool constant=false,clamp=false,allowNonpositive=false;
    double constantValue=0;
    int count=0;
    const double* temperatures=nullptr;
    const double* values=nullptr;
};
struct ThermalPropertyDeviceTable {
    bool constant=false,clamp=false,allowNonpositive=false;
    GpuReal constantValue=0;
    int count=0;
    const GpuReal* temperatures=nullptr;
    const GpuReal* values=nullptr;
};
enum class ThermalPropertyError { None,Temperature,Value,Product,Secant };
struct ThermalPropertyStatus {
    ThermalPropertyError error=ThermalPropertyError::None;
    int property=-1;
    GpuReal temperature=0,value=0;
    unsigned extrapolated=0;
};
UGKP_THERMAL_HD inline GpuReal thermalProperty(const ThermalPropertyDeviceTable& table,GpuReal T,int property,ThermalPropertyStatus& status){
    if(status.error!=ThermalPropertyError::None)return 0;
    if(!std::isfinite(T)||T<0){status.error=ThermalPropertyError::Temperature;status.property=property;status.temperature=T;return 0;}
    GpuReal result=table.constantValue;
    if(!table.constant){
        const GpuReal* x=table.temperatures;const GpuReal* y=table.values;const int n=table.count;
        if((T<x[0]||T>x[n-1])&&table.clamp)result=T<x[0]?y[0]:y[n-1];
        else if(T==x[n-1])result=y[n-1];
        else {
            if(T<x[0]||T>x[n-1])status.extrapolated|=1u<<property;
            int first=0,count=n;
            while(count){const int step=count/2,middle=first+step;if(!(T<x[middle])){first=middle+1;count-=step+1;}else count=step;}
            int lower=T<x[0]?0:T>x[n-1]?n-2:first-1;
            lower=lower<0?0:lower>n-2?n-2:lower;
            const GpuReal x0=x[lower],x1=x[lower+1];
            if(T==x0)result=y[lower];
            else if(T==x1)result=y[lower+1];
            else {
                const GpuReal width=x1-x0;GpuReal fraction=0;
                if(std::isfinite(width))fraction=(T-x0)/width;
                else {const GpuReal scale=std::abs(x0)>std::abs(x1)?std::abs(x0):std::abs(x1);fraction=(T/scale-x0/scale)/(x1/scale-x0/scale);}
                result=fraction<=.5f?y[lower]+fraction*(y[lower+1]-y[lower]):y[lower+1]+(1-fraction)*(y[lower]-y[lower+1]);
            }
        }
    }
    if(!std::isfinite(result)||(!table.allowNonpositive&&result<=0)){
        status.error=ThermalPropertyError::Value;status.property=property;status.temperature=T;status.value=result;
    }
    return result;
}
UGKP_THERMAL_HD inline GpuReal thermalProduct(GpuReal a,GpuReal b,ThermalPropertyStatus& status){
    const GpuReal value=a*b;
    if(status.error==ThermalPropertyError::None&&(!std::isfinite(value)||value<=0)){
        status.error=ThermalPropertyError::Product;status.value=value;
    }
    return value;
}
using NativeCaloricTable=ThermalPropertyDeviceTable;
#include "SolidThermalIntegral.H"
UGKP_THERMAL_HD inline GpuReal thermalSecant(const ThermalPropertyDeviceTable* tables,const GpuReal* knots,int count,
    GpuReal trial,GpuReal anchor,ThermalPropertyStatus& status){
    if(trial==anchor)return thermalProduct(thermalProperty(tables[0],anchor,0,status),thermalProperty(tables[1],anchor,1,status),status);
    const GpuReal value=thermalIntegral(tables,knots,count,anchor,trial,status)/(trial-anchor);
    if(status.error==ThermalPropertyError::None&&(!std::isfinite(value)||value<=0)){
        status.error=ThermalPropertyError::Secant;status.temperature=trial;status.value=value;
    }
    return value;
}
enum ThermalQueryFields:unsigned { ThermalCapacity=1,ThermalConductivity=2,ThermalEnergy=4,ThermalEmissivity=8,ThermalTemperatureChange=16 };
struct ThermalPropertyQuery {GpuReal trial=0,anchor=0;unsigned fields=ThermalCapacity|ThermalConductivity;GpuReal previous=0;};
struct ThermalPropertyResult {GpuReal capacity=0,conductivity=0,energy=0,emissivity=0,relativeChange=0;ThermalPropertyStatus status;bool temperatureChanged=false;};
UGKP_THERMAL_HD inline ThermalPropertyResult thermalProperties(const ThermalPropertyDeviceTable* tables,const GpuReal* knots,int count,const ThermalPropertyQuery& query){
    ThermalPropertyResult result;
    if(query.fields&ThermalCapacity)result.capacity=thermalSecant(tables,knots,count,query.trial,query.anchor,result.status);
    if(query.fields&ThermalConductivity)result.conductivity=thermalProperty(tables[2],query.trial,2,result.status);
    if(query.fields&ThermalEnergy)result.energy=thermalIntegral(tables,knots,count,query.anchor,query.trial,result.status);
    if(query.fields&ThermalEmissivity)result.emissivity=thermalProperty(tables[3],query.trial,3,result.status);
    if(query.fields&ThermalTemperatureChange){
        const GpuReal a=std::abs(query.trial),b=std::abs(query.previous);
        const GpuReal maximum=a>b?a:b;
        result.relativeChange=std::abs(query.trial-query.previous)/(maximum>1?maximum:1);
    }
    return result;
}
#include "SolidThermalIncrementMath.H"

}}
#undef UGKP_THERMAL_HD
#endif
