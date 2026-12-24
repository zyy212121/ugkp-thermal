#pragma once

namespace ugkp { namespace gpu {

// The flag and the largest sample can originate in different cells.
struct MaximumStatus {
    double value;
    int unavailable;
};

}} // namespace ugkp::gpu
