#pragma once
#include <cstring>
#include "GpuPrecisionTypes.H"


#ifdef __CUDACC__
#define UGKP_CENTRAL_HD __host__ __device__
#else
#define UGKP_CENTRAL_HD
#endif
struct CollisionStepRates
{
    GpuReal probability, velocityLoss;
};
struct CollisionCentralMoment
{
    GpuReal mass, ux, uy, uz, q;
};
UGKP_CENTRAL_HD inline CollisionCentralMoment mergeCollisionCentralMoments
(CollisionCentralMoment a, const CollisionCentralMoment b)
{
    if (b.mass <= 0.0f) return a;
    if (a.mass <= 0.0f) return b;
    const GpuReal mass = a.mass + b.mass;
    const GpuReal weight = b.mass/mass;
    const GpuReal dx = b.ux-a.ux, dy = b.uy-a.uy, dz = b.uz-a.uz;
    a.q = a.q+b.q+0.5f*a.mass*weight*(dx*dx+dy*dy+dz*dz);
    a.ux += weight*dx; a.uy += weight*dy; a.uz += weight*dz;
    a.mass = mass;
    return a;
}
UGKP_CENTRAL_HD inline CollisionCentralMoment particleCollisionCentralMoment
(GpuReal mass, GpuReal ux, GpuReal uy, GpuReal uz, GpuReal theta)
{
    return {mass, ux, uy, uz, 1.5f*mass*theta};
}


UGKP_CENTRAL_HD inline GpuReal collisionCountWord(int count)
{
#ifdef __CUDA_ARCH__
    if constexpr (sizeof(GpuReal) == sizeof(int)) return __int_as_float(count);
    else return __longlong_as_double(static_cast<long long>(count));
#else
    if constexpr (sizeof(GpuReal) == sizeof(int))
    {
        GpuReal word; std::memcpy(&word,&count,sizeof(word)); return word;
    }
    else
    {
        const long long bits = count;
        GpuReal word; std::memcpy(&word,&bits,sizeof(word)); return word;
    }
#endif
}
UGKP_CENTRAL_HD inline int collisionCountFromWord(GpuReal word)
{
#ifdef __CUDA_ARCH__
    if constexpr (sizeof(GpuReal) == sizeof(int)) return __float_as_int(word);
    else return static_cast<int>(__double_as_longlong(word));
#else
    if constexpr (sizeof(GpuReal) == sizeof(int))
    {
        int count; std::memcpy(&count,&word,sizeof(count)); return count;
    }
    else
    {
        long long bits; std::memcpy(&bits,&word,sizeof(bits)); return static_cast<int>(bits);
    }
#endif
}
template<int N,bool PoolCount=false>
UGKP_CENTRAL_HD inline void mergeCollisionMomentGroup(GpuReal (&a)[N], const GpuReal (&b)[N])
{
    static_assert(!PoolCount || N==6,"a collision pool carries five moments and the representative count");
    const auto q=mergeCollisionCentralMoments({a[0],a[1],a[2],a[3],a[4]},
                                              {b[0],b[1],b[2],b[3],b[4]});
    a[0]=q.mass;a[1]=q.ux;a[2]=q.uy;a[3]=q.uz;a[4]=q.q;
    for(int k=5;k<N;++k)
    {
        if(k==7 || (PoolCount && k==5))a[k]=collisionCountWord(collisionCountFromWord(a[k])+collisionCountFromWord(b[k]));
        else a[k]+=b[k];
    }
}
UGKP_CENTRAL_HD inline GpuReal collisionCentralTheta(const CollisionCentralMoment q)
{
    return q.mass>0.0f ? (GPU_R(2.0)/GPU_R(3.0))*(q.q/q.mass) : 0.0f;
}
#undef UGKP_CENTRAL_HD
