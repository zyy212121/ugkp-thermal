#pragma once
#include <array>
#include <cfenv>
#include <charconv>
#include <locale>
#include <ostream>
#include <type_traits>

namespace chmt { namespace io {
namespace numericCsv {
class Buffer {
    std::ostream& stream_;
    std::array<char,32768> data_;
    std::size_t size_=0;

    template<class Number>
    void field(Number value) {
        char* begin=data_.data()+size_;
        char* end=data_.data()+data_.size()-1;
        std::to_chars_result result;
        if constexpr (std::is_floating_point_v<Number>) {
            static_assert(std::is_same_v<Number,float> || std::is_same_v<Number,double>);
            result=std::to_chars(begin,end,static_cast<double>(value),std::chars_format::general,17);
        } else {
            static_assert(std::is_integral_v<Number> && sizeof(Number)>1 && sizeof(Number)<=8);
            result=std::to_chars(begin,end,value);
        }
        if (result.ec!=std::errc{}) {
            stream_.setstate(std::ios_base::failbit);
            return;
        }
        *result.ptr=',';
        size_=static_cast<std::size_t>(result.ptr-data_.data())+1;
    }
public:
    explicit Buffer(std::ostream& stream):stream_(stream){}
    void flush() {
        if (size_) stream_.write(data_.data(),static_cast<std::streamsize>(size_));
        size_=0;
    }
    template<class... Numbers> void row(Numbers... values) {
        // A binary64 at 17 significant digits or a 64-bit integer needs
        // fewer than 32 bytes, including its separator.
        constexpr std::size_t room=32*sizeof...(Numbers);
        static_assert(room>0 && room<=std::tuple_size_v<decltype(data_)>);
        if (data_.size()-size_<room) flush();
        (field(values),...);
        if (size_) data_[size_-1]='\n';
    }
};
}
template<class Rows>
void writeNumericCsvRows(std::ostream& stream,Rows rows) {
    // to_chars matches the ordinary classic-locale, round-to-nearest stream.
    // Delegate other formatting, locales, ties and flush modes to the stream.
    if (stream.flags()==(std::ios_base::dec|std::ios_base::skipws) && stream.precision()==17
        && stream.width()==0 && !stream.tie() && stream.getloc()==std::locale::classic() && std::fegetround()==FE_TONEAREST) {
        numericCsv::Buffer buffer(stream);
        rows([&](auto... values){buffer.row(values...);});
        buffer.flush();
    } else {
        rows([&](auto first,auto... rest){stream<<first;((stream<<','<<rest),...);stream<<'\n';});
    }
}
}}
