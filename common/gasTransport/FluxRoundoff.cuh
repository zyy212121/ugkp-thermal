#pragma once
#include "../gpu/CompensatedArithmetic.H"
#include "../gasNumerics/TransportStability.H"
#include <cstddef>
#include "PositiveInventory.H"
#include <type_traits>
#include <utility>

namespace ugkwp {
template<class State,class=void> struct HasSteadyFluxRoundoff : std::false_type {};
template<class State> struct HasSteadyFluxRoundoff<State,std::void_t<
    decltype(std::declval<State&>().steadyFluxRoundoff)>> : std::true_type {};

template<class State,class=void> struct HasWindowFluxRoundoff : std::false_type {};
template<class State> struct HasWindowFluxRoundoff<State,std::void_t<
    decltype(std::declval<State&>().windowFluxRoundoff)>> : std::true_type {};

// Carry unresolved conservative increments across local pseudo-time steps
// or the physical microsteps of one coupled window. Fluxes, admissibility
// and stopping tests continue to see only the published high part.
template<class State,class Real,int Components>
class FluxRoundoff {
    static constexpr bool supported=HasSteadyFluxRoundoff<State>::value || HasWindowFluxRoundoff<State>::value;
    Real volumeChange_=0;
    Real* carry_=nullptr;
    Real* initial_=nullptr;
    int cell_,cells_;
    Real pending_[supported?Components:1];
    __device__ std::size_t slot(int component) const {return std::size_t(component)*cells_+cell_;}
public:
    __device__ FluxRoundoff(State& state,int cell,bool advance):
        cell_(cell),cells_(state.nCells) {
        if constexpr(HasSteadyFluxRoundoff<State>::value)
            if(advance && state.gasSteadyMode){
                carry_=state.steadyFluxRoundoff;
                initial_=state.steadyInitialFluxRoundoff;
            }
        if constexpr(HasWindowFluxRoundoff<State>::value) if(advance){
            carry_=state.windowFluxRoundoff;
            initial_=state.windowInitialFluxRoundoff;
        }
    }
    __device__ void relativeVolumeChange(Real change) {volumeChange_=change;}
    template<class Value>
    __device__ Value advance(int k,Value old,Value ratio,Value scale,Value flux,Value rounded) {
        if constexpr(HasWindowFluxRoundoff<State>::value) if(carry_) {
            const auto q=transport::windowIncrement(old,Value(carry_[slot(k)]),Value(volumeChange_),scale,flux);
            pending_[k]=Real(q.low);
            return q.high;
        }
        if constexpr(HasSteadyFluxRoundoff<State>::value) if(carry_) {
            ugkp::gpu::CompensatedValue<Value> q{old,Value(carry_[slot(k)])};
            if(ratio!=Value(1))q=q.times(ratio);
            q.addProduct(scale,flux);
            pending_[k]=Real(q.low);
            return q.high;
        }
        return rounded;
    }
    template<class Value>
    __device__ Value blend(int k,Value initial,Value stage,Value weight) {
        if constexpr(supported) if(carry_) {
            const auto i=slot(k);
            ugkp::gpu::CompensatedValue<Value> a{initial,Value(initial_[i])};
            const ugkp::gpu::CompensatedValue<Value> b{stage,Value(carry_[i])};
            // SSPRK uses complementary weights. The affine form preserves
            // an identical initial and stage value at every precision.
            a.addProduct(weight,b.minus(a));
            pending_[k]=Real(a.low);
            return a.high;
        }
        return transport::stageBlend(initial,stage,weight);
    }
    // A validated closure projection replaces this trial species value.
    // Carry the rounding of the accepted subtraction into the next stage.
    template<class Value>
    __device__ Value project(int k,Value target,Value independent,Value published) {
        if constexpr(supported) if(carry_){
            const ugkp::gpu::CompensatedValue<Value> total{target,0};
            pending_[k]=Real(total.shifted(-independent).low);
        }
        return published;
    }
    __device__ void saveInitial(int count) const {
        if constexpr(supported) if(carry_)
            for(int k=0;k<count;++k)
                initial_[slot(k)]=carry_[slot(k)];
    }
    __device__ void commit(int count) const {
        if constexpr(supported) if(carry_)
            for(int k=0;k<count;++k)carry_[slot(k)]=pending_[k];
    }
};
} // namespace ugkwp
