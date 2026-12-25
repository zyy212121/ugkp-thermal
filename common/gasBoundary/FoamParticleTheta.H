#pragma once
#include "FoamInput.H"
namespace ugkp { namespace boundary { namespace foam {
class ParticleThetaProgram {
    std::vector<int> patchFunctions_;
    std::vector<Function> functions_;
    std::vector<Term> terms_;
    int first_=0;
public:
    void configure(Definition& boundary,const volScalarField* theta) {
        patchFunctions_.clear();functions_.clear();terms_.clear();
        if(!theta)return;
        const auto& fields=theta->boundaryField();
        first_=int(boundary.functions.size());
        const int begin=int(boundary.terms.size());
        forAll(fields,patch) {
            const auto& field=fields[patch];
            if(field.type()!="uniformFixedValue"||!field.size())continue;
            const auto& pp=field.patch();
            if(pp.coupled()||boundary.faces[pp.start()].geometry!=int(Geometry::Standard))continue;
            try {
                OStringStream os;os.precision(17);field.write(os);
                IStringStream is(os.str());const dictionary config(is);
                const int id=appendFunction<scalar>(boundary,config,"uniformValue");
                if(id<0)throw std::runtime_error("missing uniformValue");
                if(boundary.functions[id].kind==FunctionKind::Constant) {
                    boundary.functions.pop_back();
                    continue;
                }
                if(patchFunctions_.empty())patchFunctions_.resize(fields.size(),-1);
                patchFunctions_[patch]=id;
            } catch(const std::exception& e) {
                FatalErrorInFunction<<"theta patch "<<pp.name()<<": "<<e.what()<<exit(FatalError);
            }
        }
        if(patchFunctions_.empty())return;
        functions_.assign(boundary.functions.begin()+first_,boundary.functions.end());
        terms_.assign(boundary.terms.begin()+begin,boundary.terms.end());
        for(auto& fn:functions_)fn.begin-=begin;
    }
    void appendSource(std::vector<int>& indices,label patch)const {
        if(!patchFunctions_.empty())indices.push_back(patchFunctions_[patch]);
    }
    void mirror(volScalarField& theta,double time)const {
        if(patchFunctions_.empty())return;
        const View view{nullptr,functions_.data(),terms_.data(),0};
        auto& fields=theta.boundaryFieldRef();
        forAll(fields,patch) {
            const int id=patchFunctions_[patch];
            if(id>=0)fields[patch]==evaluate(view,id-first_,time,0);
        }
    }
};
}}}
