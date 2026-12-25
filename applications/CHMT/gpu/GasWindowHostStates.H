#pragma once
#include "../core/HostState.H"
#include <memory>
#include <type_traits>
#include <utility>

namespace chmt {

class GasWindowHostStates {
    std::unique_ptr<HostState> trial_;
public:
    HostState accepted;
    bool residentParticles=false;

    const HostState& trial() const { return trial_ ? *trial_ : accepted; }

    // The publisher fills both stage arrays from the window's geometry.
    void copyEndpointFields(HostState& out) const {
        const auto& state = trial();
        static_cast<HostDynamicState&>(out) = state;
        out.gasMesh = state.gasMesh;
        out.solidMesh = state.solidMesh;
    }

    HostState& editTrial() {
        if (!trial_) {
            if (!residentParticles) trial_ = std::make_unique<HostState>(accepted);
            else {
                auto state = std::make_unique<HostState>();
                static_cast<HostFieldState&>(*state) = accepted;
                state->gasMesh = accepted.gasMesh;
                state->solidMesh = accepted.solidMesh;
                state->gasStages = accepted.gasStages;
                state->solidStages = accepted.solidStages;
                trial_ = std::move(state);
            }
        }
        return *trial_;
    }

    void startFrom(const HostState& state) {
        if (&state == &accepted) trial_.reset();
        else if (&state != trial_.get()) trial_ = std::make_unique<HostState>(state);
    }

    void accept(HostState state) noexcept {
        static_assert(std::is_nothrow_move_assignable<HostState>::value,
            "publish a complete state before retiring a gas trial");
        accepted = std::move(state);
        trial_.reset();
    }
};
}
