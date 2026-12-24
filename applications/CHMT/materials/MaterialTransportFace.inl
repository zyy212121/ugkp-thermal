CHMT_HD inline bool reconstructDarcy(const MaterialMeshView& m,const SolidQ* q,const PhysicsConfig& p,
    const MaterialPrimitive* primitive,int cell,int face,dry::PoreFaceState<Ns>& donor){
    const bool periodic=m.owner[face]!=cell&&m.boundaryKind[face]==BoundaryKind::Periodic;
    const auto d=m.faceCentres[periodic?m.periodicPartner[face]:face]-m.cellCentres[cell];
    const PhysicalVec3 offset{PhysicalReal(d.x),PhysicalReal(d.y),PhysicalReal(d.z)};
    materialPhysicalStencil::Symmetric3 matrix;
    PhysicalVec3 rhs[Ns+1]{};
    PhysicalReal centre[Ns+1],lo[Ns+1],hi[Ns+1];
    const auto componentAt=[&](int i,int k)->PhysicalReal{
        if(k==Ns)return primitive[i].temperature;
        const auto porosity=primitive[i].porosity;
        return porosity>0?q[i].pore[k]/(PhysicalReal(m.volumes[i])*porosity):PhysicalReal(0);
    };
    for(int k=0;k<=Ns;++k)centre[k]=lo[k]=hi[k]=componentAt(cell,k);
    for(int e=m.cellFaceOffsets[cell];e<m.cellFaceOffsets[cell+1];++e){
        const int f=m.cellFaces[e],other=otherCell(m,cell,f);
        if(other<0)continue;
        const auto dx=displacement(m,cell,f,other);
        const auto d2=dot(dx,dx);
        if(!finite(d2))return false;
        const auto weight=d2>0?PhysicalReal(1)/d2:PhysicalReal(0);
        for(int k=0;k<=Ns;++k){
            const auto value=componentAt(other,k);
            if(k==0)materialPhysicalStencil::addLeastSquares(matrix,rhs[k],dx,value-centre[k]);
            else rhs[k]+=dx*(weight*(value-centre[k]));
            lo[k]=minValue(lo[k],value);hi[k]=maxValue(hi[k],value);
        }
    }
    const auto projection=materialPhysicalStencil::solveLeastSquares(matrix,offset,p.numerics.reconstructionMaximumIterations);
    for(int k=0;k<=Ns;++k){
        const auto delta=dot(projection,rhs[k]);
        if(!finite(delta))return false;
        const auto slope=p.reconstruction==ReconstructionMode::LimitedLinear
            ?materialReconstructionLimiter(centre[k],lo[k],hi[k],delta):PhysicalReal(1);
        const auto next=centre[k]+slope*delta;
        if(!finite(next)||next<0)return false;
        if(k<Ns){donor.massFraction[k]=next;donor.density+=next;}
        else donor.temperature=next;
    }
    if(!finite(donor.density)||!(donor.temperature>0))return false;
    if(donor.density>0)for(int k=0;k<Ns;++k)donor.massFraction[k]/=donor.density;
    return true;
}

template<bool PhysicalTransport=true>
CHMT_HD inline MaterialTransportError face(const MaterialMeshView& m,const SolidQ* q,
    const PhysicsConfig& p,const Real* swept,Real interval,int f,const MaterialTransportWorkspace& w) {
    w.faceDiffusionLossLeft[f]=0;w.faceDiffusionLossRight[f]=0;
    auto* split=w.splitFlux?&w.splitFlux[f]:nullptr;
    const auto kind=m.boundaryKind[f];const int left=m.owner[f];int right=m.neighbour[f];
        if(kind==BoundaryKind::Interface||kind==BoundaryKind::Empty){w.faceFlux[f]={};return MaterialTransportError::None;}
        if(kind==BoundaryKind::Periodic){if(f>m.periodicPartner[f])return MaterialTransportError::None;right=m.owner[m.periodicPartner[f]];}
        const auto& areaVector=m.areaVectors[f];
        const PhysicalVec3 physicalArea{PhysicalReal(areaVector.x),PhysicalReal(areaVector.y),PhysicalReal(areaVector.z)};
        const PhysicalReal area=mag(physicalArea);
        const PhysicalReal meshRate=swept?PhysicalReal(swept[f])/PhysicalReal(interval):PhysicalReal(0);
        const PhysicalVec3 normal=physicalArea/area;
        if(!finite(meshRate)){return MaterialTransportError::AleSweep;}
        SolidQ flux;
        if(meshRate!=0){
            SolidQ density;
            MaterialPrimitive donor;
            if(!reconstruct(m,q,p,meshRate<=0||right<0?left:right,f,density,split?&donor:nullptr))
                return MaterialTransportError::AleReconstruction;
            if(split){split->sweptTemperature=donor.temperature;density.energy=0;}
            flux=materialAleFlux(density,1,meshRate);
            if(split)for(int s=0;s<Ns;++s)split->sweptPore[s]=flux.pore[s];
        }
        if constexpr(PhysicalTransport)if(right>=0){const PhysicalVec3 dx=displacement(m,left,f,right);const PhysicalReal distance=dot(dx,normal);MaterialPrimitive a=w.primitive[left],b=w.primitive[right];
            SolidQ physical;
            PhysicalReal normalPressureGradient=0;
            if(!darcyNormalPressureGradient<false>(dx,normal,b.pressure-a.pressure,
                w.pressureGradient[left],w.pressureGradient[right],normalPressureGradient)){
                return MaterialTransportError::DarcyFace;}
            PhysicalReal velocity=0;
            const PhysicalReal permeability=p.constitutive.variablePermeability()
                ?facePermeability(m,f,left,right,a.permeability,b.permeability):p.permeability;
            if(split)split->permeability=permeability;
            if(permeability>0)velocity=dry::darcyVelocity(permeability,p.poreViscosity,
                normalPressureGradient,PhysicalReal(.5)*(a.poreDensity+b.poreDensity),dot(p.gravity,normal));
            auto poreLeft=dryAdapter::poreState(q[left],a),poreRight=dryAdapter::poreState(q[right],b);
            dryAdapter::completePorePair(poreLeft,poreRight);


            std::array<PhysicalReal,Ns> diffusivity{};
            for(int species=0;species<Ns;++species)diffusivity[species]=p.poreEffectiveDiffusivity[species];
            dry::PoreFaceState<Ns> reconstructed;
            const bool secondOrder=p.spatialOrder==2&&velocity!=0;
            if(secondOrder&&!reconstructDarcy(m,q,p,w.primitive,velocity>=0?left:right,f,reconstructed))
                return MaterialTransportError::DarcyReconstruction;
            const auto& donor=secondOrder?reconstructed:(velocity>=0?poreLeft:poreRight);
            struct FaceCalorics {
                const PhysicsConfig& p;
                const dry::PoreFaceState<Ns>& a;
                const dry::PoreFaceState<Ns>& b;
                const dry::PoreFaceState<Ns>& donor;
                bool computeEnergy;
                CHMT_HD EnergyReal enthalpy(std::size_t species,EnergyReal T)const {

                    return !computeEnergy||(a.density==0&&b.density==0&&donor.density==0)
                        ||(a.massFraction[species]==0&&b.massFraction[species]==0&&donor.massFraction[species]==0)
                        ? 0 : speciesH(p.species[species],T);
                }
            } calorics{p,poreLeft,poreRight,donor,!split};


            auto poreFlux=dry::poreFaceFlux(poreLeft,poreRight,distance,velocity,diffusivity,0,calorics,&donor);




            PhysicalReal leftMass=0,rightMass=0;
            for(int species=0;species<Ns;++species){leftMass+=q[left].pore[species];rightMass+=q[right].pore[species];}
            if(leftMass>0)w.faceDiffusionLossLeft[f]=area*poreFlux.diffusionLossLeft/leftMass;
            if(rightMass>0)w.faceDiffusionLossRight[f]=area*poreFlux.diffusionLossRight/rightMass;
            for(int species=0;species<Ns;++species)physical.pore[species]=area*poreFlux.species[species];
            physical.energy=EnergyReal(area)*poreFlux.energy;
            if(split){
                split->darcyFromLeft=velocity>=0;
                split->darcyTemperature=donor.temperature;
                for(int s=0;s<Ns;++s){
                    split->darcyPore[s]=area*poreFlux.advection[s];
                    split->diffusivePore[s]=area*poreFlux.diffusion[s];
                }
            }
            if(!finite(physical.energy)){return MaterialTransportError::DarcyFace;}
            flux=addSolid(flux,physical);
        }
        w.faceFlux[f]=flux;if(kind==BoundaryKind::Periodic)w.faceFlux[m.periodicPartner[f]]=addSolid(SolidQ{},flux,-1);
    return MaterialTransportError::None;
}
