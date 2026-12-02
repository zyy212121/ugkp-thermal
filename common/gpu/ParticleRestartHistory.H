#pragma once

namespace ugkp { namespace gpu {

// A checkpoint can supply particle slots and an authoritative incoming pore
// volume in either order. An unmatched part belongs only to this restore.
struct ParticleRestartHistory
{
    enum class Pending : unsigned char { none, particles, unitHistory, occupiedHistory };
    Pending pending = Pending::none;

    bool hasIncomingWork() const { return pending == Pending::occupiedHistory; }

    void acceptHistory(bool occupied)
    {
        if (pending == Pending::particles) pending = Pending::none;
        else pending = occupied ? Pending::occupiedHistory : Pending::unitHistory;
    }

    bool initialiseFromParticles()
    {
        const bool supplied = pending == Pending::occupiedHistory || pending == Pending::unitHistory;
        pending = supplied ? Pending::none : Pending::particles;
        return !supplied;
    }

    void finishRestore() { pending = Pending::none; }
};

}}
