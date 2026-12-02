#pragma once
#include <algorithm>
#include <fstream>
#include <ostream>
#include <stdexcept>

namespace ugkp { namespace gpu {
class RestartZeroExtent {
    bool seekable_;
public:
    // Only a freshly truncated file can safely seek over implicit zeros.
    explicit RestartZeroExtent(std::ofstream& file)
    : seekable_(file.rdbuf()->pubseekoff(0,std::ios::cur,std::ios::out) != std::streampos(-1)) {}

    // Streams with unknown contents or seeking capabilities receive literal bytes.
    explicit RestartZeroExtent(std::ostream&) : seekable_(false) {}

    void operator()(std::ostream& out,std::size_t bytes) const {
        if (!bytes) return;
        static const char zeros[8192] = {};
        if (seekable_ && bytes >= sizeof(zeros)) {
            out.seekp(static_cast<std::streamoff>(bytes-1),std::ios::cur);
            out.put(0);  // Seeking alone does not extend a trailing zero field.
        } else {
            while (bytes && out) {
                const auto count=std::min(bytes,sizeof(zeros));
                out.write(zeros,count);
                bytes-=count;
            }
        }
        if (!out) throw std::runtime_error("failed writing restart zero field");
    }
};
}}
