#pragma once
#include "Definition.H"
#include "../FoamSolverScheme.H"
#include "fvCFD.H"
#include "emptyPolyPatch.H"
#include "wedgePolyPatch.H"
#include "symmetryPolyPatch.H"
#include "symmetryPlanePolyPatch.H"
#include "wallPolyPatch.H"
#include "cyclicPolyPatch.H"
#include "inletOutletFvPatchField.H"
#include "waveTransmissiveFvPatchField.H"
#include "OStringStream.H"
#include "IStringStream.H"
#include "TableReader.H"

namespace ugkp { namespace boundary {
namespace foam {
using namespace Foam;

inline bool canInjectParticles(const polyPatch& patch)
{
    return !patch.coupled() && !isA<wallPolyPatch>(patch)
        && !isA<emptyPolyPatch>(patch) && !isA<wedgePolyPatch>(patch)
        && !isA<symmetryPolyPatch>(patch) && !isA<symmetryPlanePolyPatch>(patch);
}

template<class Patch> dictionary configuration(const Patch& field) {
    OStringStream os;
    os.precision(std::numeric_limits<scalar>::max_digits10);
    field.write(os);
    IStringStream is(os.str());
    return dictionary(is);
}
inline int scalarMode(const word& type,bool fixes,bool strict) {
    if(type=="totalPressure"||type=="totalTemperature")return int(Scalar::Total);
    if(type=="fixedValue"||type=="uniformFixedValue")return int(Scalar::Fixed);
    if(type=="zeroGradient"||type=="calculated"||type=="waveTransmissive")return 0;
    if(!strict)return fixes?1:0;
    throw std::runtime_error("unsupported resident scalar boundary: "+std::string(type));
}
template<class Type> int appendFunction(Definition& out,const dictionary& dict,const word& key) {
    if(!dict.found(key))return -1;
    const int first=int(out.functions.size());
    const dictionary* sub=dict.isDict(key)?&dict.subDict(key):nullptr;
    word kind;ITstream* input=nullptr;
    if(sub)kind=word(sub->lookup("type"));
    else {input=&dict.lookup(key);*input>>kind;}
    Function fn;fn.begin=int(out.terms.size());
    Type constant=pTraits<Type>::zero;
    List<Tuple2<scalar,Type>> rows;
    List<Tuple2<scalar,scalar>> powers;
    if(kind=="constant") {
        if(sub)sub->lookup("value")>>constant;else *input>>constant;
    } else if(kind=="table"||kind=="tableFile") {
        fn.kind=FunctionKind::Table;
        if(sub) {
            TableReader<Type>::New(key,*sub,rows);
        } else {
            if(kind=="tableFile")throw std::runtime_error("tableFile requires a function dictionary");
            *input>>rows;
        }
        if(sub) {
            const word interpolation=sub->lookupOrDefault<word>("interpolationScheme","linear");
            if(interpolation!="linear")throw std::runtime_error("resident table supports linear interpolation");
            const word bounds=sub->lookupOrDefault<word>("outOfBounds","clamp");
            if(bounds=="repeat")fn.bounds=Bounds::Repeat;
            else if(bounds!="clamp"&&bounds!="warn")throw std::runtime_error("resident table supports clamp or repeat bounds");
        }
        fn.count=rows.size();
    } else if(kind=="polynomial") {
        if(pTraits<Type>::nComponents!=1)throw std::runtime_error("resident polynomial requires scalar coefficients");
        fn.kind=FunctionKind::Polynomial;
        if(sub)sub->lookup("coeffs")>>powers;else *input>>powers;
        fn.count=powers.size();
    } else throw std::runtime_error("unsupported resident function: "+std::string(kind));
    for(int c=0;c<pTraits<Type>::nComponents;++c) {
        fn.begin=int(out.terms.size());fn.constant=GpuReal(Foam::component(constant,c));
        for(const auto& row:rows)out.terms.push_back(Term::table(row.first(),GpuReal(Foam::component(row.second(),c))));
        for(const auto& term:powers)out.terms.push_back(Term::polynomial(GpuReal(term.first()),GpuReal(term.second())));
        out.functions.push_back(fn);
    }
    return first;
}
template<class Type> void function(Definition& out,const dictionary& dict,const word& key,
    int firstComponent,std::vector<Face>& faces,int start,int count) {
    const int first=appendFunction<Type>(out,dict,key);
    if(first<0)return;
    for(int c=0;c<pTraits<Type>::nComponents;++c)
        for(int i=0;i<count;++i)faces[start+i].function[firstComponent+c]=first+c;
}



inline bool residentEpsilonFunctionSupported(const dictionary& dict,const word& key) {
    if(!dict.found(key))return false;
    dictionary input(dict);
    const dictionary* sub=input.isDict(key)?&input.subDict(key):nullptr;
    word kind;
    if(sub) {
        if(!sub->found("type"))return false;
        kind=word(sub->lookup("type"));
    } else input.lookup(key)>>kind;
    if(kind=="constant"||kind=="polynomial")return true;
    if(kind!="table"&&kind!="tableFile")return false;
    if(kind=="tableFile"&&!sub)return false;
    if(sub) {
        const word interpolation=sub->lookupOrDefault<word>("interpolationScheme","linear");
        const word bounds=sub->lookupOrDefault<word>("outOfBounds","clamp");
        if(interpolation!="linear"||(bounds!="clamp"&&bounds!="warn"&&bounds!="repeat"))return false;
    }
    return true;
}
inline scalar epsilonTermAmplitude(FunctionKind kind,const Term& term) {
    return kind==FunctionKind::Polynomial ? term.coefficient() : term.value;
}
inline scalar epsilonStartupSnapshot(const scalar value,const int mode) {


    const GpuReal stored=GpuReal(value);
    return mode!=0&&std::isfinite(stored)?scalar(stored):scalar(0);
}



inline bool retainFiniteEpsilonProgram(Definition& out,std::size_t functions,
    std::size_t terms,int start,int count) {
    bool finite=true;
    for(std::size_t i=functions;i<out.functions.size();++i) {
        const auto& f=out.functions[i];
        finite=finite&&std::isfinite(f.constant);
        for(int j=0;j<f.count;++j) {
            const auto& t=out.terms[f.begin+j];
            if((f.kind==FunctionKind::Polynomial?!std::isfinite(t.coefficient()):!std::isfinite(t.time))||!std::isfinite(t.value))finite=false;
        }
    }
    if(!finite) {
        out.functions.resize(functions);out.terms.resize(terms);
        for(int i=0;i<count;++i)out.faces[start+i].function[SolidFraction]=-1;
    }
    return finite;
}
inline void readComposition(const fvMesh& mesh,const PtrList<volScalarField>& Y,Definition& d) {
    if(Y.empty())return;
    forAll(mesh.boundaryMesh(),patch) {
        const auto& pp=mesh.boundaryMesh()[patch];
        const bool fixed=Y[0].boundaryField()[patch].fixesValue();
        bool scheduled=false;
        forAll(Y,k) {
            const auto& field=Y[k].boundaryField()[patch];
            if(field.fixesValue()!=fixed)
                throw std::runtime_error("species must share one boundary composition policy on "+std::string(pp.name()));
            scheduled=scheduled||field.type()=="uniformFixedValue";
        }
        int mode=fixed?Face::fixedComposition:Face::extrapolateComposition;
        if(scheduled && pp.size()) {
            mode=Face::compositionFunctionBase+int(d.functions.size());
            forAll(Y,k) {
                const auto& field=Y[k].boundaryField()[patch];
                if(field.type()=="uniformFixedValue") {
                    if(appendFunction<scalar>(d,configuration(field),"uniformValue")<0)
                        throw std::runtime_error("missing uniformValue for composition on "+std::string(pp.name()));
                } else {
                    Function unchanged;
                    unchanged.kind=FunctionKind::FaceValue;
                    d.functions.push_back(unchanged);
                }
            }
        }
        for(int i=0;i<pp.size();++i)d.faces[pp.start()+i].compositionMode=mode;
    }
}
template<class Field> void initialiseStaticPatches(Field& field) {
    forAll(field.boundaryField(),patch) {
        const auto type=field.boundaryField()[patch].type();
        if(type=="totalPressure"||type=="totalTemperature"||type=="pressureInletOutletVelocity"
            ||type=="uniformFixedValue"||type=="inletOutlet"||type=="waveTransmissive")continue;
        field.boundaryFieldRef()[patch].evaluate();
    }
}
inline Definition read(const fvMesh& mesh,const volScalarField& rho,const volVectorField& U,
    const volScalarField& p,const volScalarField& T,bool strict=true,
    const std::vector<Kind>* prescribedKinds=nullptr) {
    Definition out;out.faces.resize(mesh.nFaces());
    forAll(mesh.boundaryMesh(),patch) {
        const auto& pp=mesh.boundaryMesh()[patch];const int start=pp.start(),size=pp.size();
        int geometry=0;
        if(isA<emptyPolyPatch>(pp))geometry=4;
        else if(isA<cyclicPolyPatch>(pp))geometry=5;
        else if(pp.coupled())throw std::runtime_error("resident boundary requires serial or translational cyclic geometry: "+std::string(pp.name()));
        else if(isA<wedgePolyPatch>(pp)||isA<symmetryPolyPatch>(pp)||isA<symmetryPlanePolyPatch>(pp))geometry=1;
        else if(isA<wallPolyPatch>(pp))geometry=2;
        const bool isWedge=isA<wedgePolyPatch>(pp);
        if(isWedge && size>0) {
            const auto& wedge=refCast<const wedgePolyPatch>(pp);
            WedgePatch w;w.begin=start;w.count=size;
            const auto& transform=wedge.faceT();
            for(int i=0;i<3;++i) {
                w.axis[i]=GpuReal(wedge.axis()[i]);
                w.centreNormal[i]=GpuReal(wedge.centreNormal()[i]);
                for(int j=0;j<3;++j)w.faceTransform[3*i+j]=GpuReal(transform(i,j));
            }
            out.wedges.push_back(w);
        }
        if(geometry==4) {for(int i=0;i<size;++i)out.faces[start+i].geometry=4;continue;}
        const auto& rp=rho.boundaryField()[patch];const auto& up=U.boundaryField()[patch];
        const auto& ppv=p.boundaryField()[patch];const auto& tp=T.boundaryField()[patch];
        if(rp.size()!=size||up.size()!=size||ppv.size()!=size||tp.size()!=size)
            throw std::runtime_error("resident boundary field size mismatch");
        const bool check=strict&&(geometry==0||geometry==2);
        const auto rd=configuration(rp),ud=configuration(up),pd=configuration(ppv),td=configuration(tp);
        int rm=scalarMode(rp.type(),rp.fixesValue(),check),pm=scalarMode(ppv.type(),ppv.fixesValue(),check),tm=scalarMode(tp.type(),tp.fixesValue(),check);
        int um=0;
        const bool inletOutlet=isA<inletOutletFvPatchField<vector>>(up);
        if(up.type()=="pressureInletOutletVelocity")um=int(Velocity::PressureInletOutlet);
        else if(inletOutlet)um=int(Velocity::InletOutlet);
        else if(up.type()=="fixedValue"||up.type()=="uniformFixedValue"||up.type()=="noSlip")um=int(Velocity::Fixed);
        else if(up.type()!="zeroGradient"&&check)throw std::runtime_error("unsupported resident velocity boundary: "+std::string(up.type()));
        else if(!check&&up.fixesValue())um=1;
        const bool wave=isA<waveTransmissiveFvPatchField<scalar>>(ppv);
        scalarField p0,T0;
        if(pm==2)p0=scalarField("p0",pd,size);
        if(tm==2)T0=scalarField("T0",td,size);
        for(int i=0;i<size;++i) {
            auto& f=out.faces[start+i];f.geometry=geometry;
            f.rhoMode=rm;f.uMode=um;f.pMode=pm;f.tMode=tm;
            f.value[Density]=rp[i];f.value[Pressure]=pm==2?p0[i]:ppv[i];f.value[Temperature]=tm==2?T0[i]:tp[i];
            vector velocity=up[i];
            if(inletOutlet)velocity=refCast<const inletOutletFvPatchField<vector>>(up).refValue()[i];
            if(um==4)velocity=vector::zero;
            f.value[Ux]=velocity.x();f.value[Uy]=velocity.y();f.value[Uz]=velocity.z();
            if(pm==2) {
                f.pressureGamma=pd.lookupOrDefault<scalar>("gamma",1);
                f.compressiblePressure=pd.lookupOrDefault<word>("psi","none")!="none";
            }
            if(tm==2)f.temperatureGamma=readScalar(td.lookup("gamma"));
            if(wave) {
                const auto& w=refCast<const waveTransmissiveFvPatchField<scalar>>(ppv);
                f.wave=1;f.waveGamma=w.gamma();f.waveFieldInf=w.fieldInf();f.waveLInf=w.lInf();
            }
            if(prescribedKinds&&!isWedge&&pm!=2&&tm!=2&&um!=4
                &&rp.type()!="uniformFixedValue"&&up.type()!="uniformFixedValue"
                &&ppv.type()!="uniformFixedValue"&&tp.type()!="uniformFixedValue") {
                const Kind kind=prescribedKinds->at(start+i);
                f=prescribed(kind,tm==1,rp[i],up[i].x(),up[i].y(),up[i].z(),ppv[i],tp[i]);
            }
        }
        if(rp.type()=="uniformFixedValue")function<scalar>(out,rd,"uniformValue",Density,out.faces,start,size);
        if(up.type()=="uniformFixedValue")function<vector>(out,ud,"uniformValue",Ux,out.faces,start,size);
        if(ppv.type()=="uniformFixedValue")function<scalar>(out,pd,"uniformValue",Pressure,out.faces,start,size);
        if(tp.type()=="uniformFixedValue")function<scalar>(out,td,"uniformValue",Temperature,out.faces,start,size);
        if(um==4)function<vector>(out,ud,"tangentialVelocity",Ux,out.faces,start,size);
    }



    if(mesh.foundObject<volScalarField>("epsilonS")) {
        const auto& eps=mesh.lookupObject<volScalarField>("epsilonS");
        forAll(mesh.boundaryMesh(),patch) {
            const auto& pp=mesh.boundaryMesh()[patch];


            if(isA<emptyPolyPatch>(pp))continue;
            const auto& field=eps.boundaryField()[patch];
            const auto config=configuration(field);
            const int mode=field.fixesValue()?1:0;
            for(int i=0;i<pp.size();++i) {
                auto& face=out.faces[pp.start()+i];
                face.solidMode=mode;face.value[SolidFraction]=epsilonStartupSnapshot(field[i],mode);
            }
            if(field.type()=="uniformFixedValue"
                &&residentEpsilonFunctionSupported(config,"uniformValue")) {


                const auto functions=out.functions.size(),terms=out.terms.size();
                function<scalar>(out,config,"uniformValue",SolidFraction,out.faces,pp.start(),pp.size());
                if(retainFiniteEpsilonProgram(out,functions,terms,pp.start(),pp.size())) {
                    for(int i=0;i<pp.size();++i)
                        if(out.faces[pp.start()+i].function[SolidFraction]>=0)
                            out.faces[pp.start()+i].value[SolidFraction]=0;
                } else {
                    WarningInFunction
                        << "epsilonS patch " << pp.name()
                        << ": nonfinite resident uniformValue data; retaining the legacy startup snapshot "
                        << "(not a GPU time-varying program)." << nl;
                }
            } else if(field.type()=="uniformFixedValue") {
                WarningInFunction
                    << "epsilonS patch " << pp.name()
                    << ": this uniformValue program is outside the resident evaluator; "
                    << "retaining the legacy startup snapshot (not a GPU time-varying program)."
                    << nl;
            }
        }
    }
    const auto& scheme=ugkp::solverControls::startupScheme(mesh.time());
    if(!out.wedges.empty() || scheme.section("particle",mesh.name()).found("wedgeMean")) {
        const word mean=scheme.value("particle","wedgeMean",word("full"),"full",mesh.name());
        if(mean!="noSwirl" && mean!="full")
            throw std::runtime_error("particle.wedgeMean must be full or noSwirl");
        out.noSwirl=mean=="noSwirl";
    }
    validate(out);
    if(out.noSwirl)
        validateSingleLayer(out.wedges,mesh.nCells(),mesh.faceOwner());
    return out;
}
}}
}
