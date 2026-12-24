#pragma once
#include "Field.H"
#include <limits>
#include <type_traits>

namespace Foam {

template<class To,class From>
inline To gpuHostValue(const From value)
{
    if (std::numeric_limits<To>::is_integer
        && (static_cast<long double>(value)<static_cast<long double>(std::numeric_limits<To>::lowest())
            || static_cast<long double>(value)>static_cast<long double>(std::numeric_limits<To>::max())))
        FatalErrorInFunction<<"Consumed index cannot be represented by the GPU C ABI: "
            <<static_cast<long double>(value)<<exit(FatalError);
    return static_cast<To>(value);
}

template<class To>
class GpuHostReadView
{
    Field<To> converted_;
    const To* values_;
public:

    template<class From> explicit GpuHostReadView(const UList<From>& values)
    {
        if constexpr (std::is_same<To,From>::value)
            values_=values.begin();
        else
        {
            converted_.setSize(values.size());
            forAll(values,i) converted_[i]=gpuHostValue<To>(values[i]);
            values_=converted_.begin();
        }
    }
    const To* begin() const {return values_;}
};

}
