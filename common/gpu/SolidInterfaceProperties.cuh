__global__ void interfaceThermalState(int count,const int* faces,const int* contact,const GpuReal* boundaryTemperature,
    const NativeCaloricTable* tables,GpuReal* temperature,GpuReal* effusivity,
    ThermalPropertyResult* status,bool includeEmissivity,GpuReal* emissivity,FixedGradientBoundary boundary){
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const auto* wall=boundary.face(faces[i]);
    const auto t=wall?wall->temperature:CompensatedValue<GpuReal>{boundaryTemperature[faces[i]],0};
    temperature[i]=t.high;effusivity[i]=0;
    ThermalPropertyResult result;
    if(contact[i]){
        const auto rho=lookupSolidProperty(tables[0],t,0,result.status);
        const auto cp=lookupSolidProperty(tables[1],t,1,result.status);
        result.capacity=thermalProduct(rho.high,cp.high,result.status);
        const auto k=lookupSolidProperty(tables[2],t,2,result.status);
        result.conductivity=k.high;
        effusivity[i]=std::sqrt(rho.times(cp).times(k).high);
    }
    if(includeEmissivity)result.emissivity=lookupSolidProperty(tables[3],t,3,result.status).high;
    emissivity[i]=result.emissivity;status[i]=result;
}
