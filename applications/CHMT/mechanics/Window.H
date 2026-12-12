#pragma once
#include <cstddef>
namespace chmt {
struct MaterialBackend;
// Borrowed after the material graph completes. No host temperature or load staging.
struct MechanicalInput {
    void* stream=nullptr;
    const void* offsets=nullptr;
    const void* impulse=nullptr;
    std::size_t stride=0,cells=0,faces=0;
    double origin=0;
};
MechanicalInput mechanicalInput(MaterialBackend&);
}
