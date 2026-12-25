#pragma once
#include <type_traits>
#include "wall/GpuColdWall1DHandles.cuh"
#include "GpuParticleFields.cuh"


template<bool HasContactAge, bool PackedCold1D>
struct CellLocalThermalExtraFields
{
    template<class State, class Pair>
    static __host__ __device__ __forceinline__ void forEachColumn(State& s, Pair pair)
    {
#define GPU_PAIR_FIELD(src, dest, unused) pair(s.src, s.dest);
        if constexpr (HasContactAge)
        {
            GPU_PARTICLE_FIELDS_SEPARATE_AGE(GPU_PAIR_FIELD)
        }
        GPU_PARTICLE_FIELDS_CONTACT_SCALAR(GPU_PAIR_FIELD)
        if (s.coldWallSolidificationEnabled != 0)
        {
            if constexpr (Foam::gpuWall::HasColdHandles<State>::value)
                pair(s.pColdHandle,s.compactPColdHandle);
            else {
                GPU_PARTICLE_FIELDS_COLD1D_ARRAY(GPU_PAIR_FIELD)
                GPU_PARTICLE_FIELDS_COLD1D_SCALAR(GPU_PAIR_FIELD)
            }
        }
#undef GPU_PAIR_FIELD
    }
    template<class State>
    static constexpr bool relocatable() { return Foam::gpuWall::HasColdHandles<State>::value; }
    template<class State>
    static __device__ __forceinline__ void remapPublished(State& s, const int* slot, unsigned first, unsigned stride)
    {
        const unsigned bound = *s.wallBoundParticleCountDevice;
        for (unsigned i = first; i < bound; i += stride)
            s.wallBoundParticleIndex[i] = slot[s.wallBoundParticleIndex[i]];
    }
    template<int Width, bool Packed, class Scalar>
    static __device__ __forceinline__ void copyArray
    (const Scalar* src, Scalar* dest, const int i, const int dst)
    {
        if constexpr (Packed && Width % 4 == 0 && std::is_same<Scalar, float>::value)
        {
            #pragma unroll
            for (int j = 0; j < Width/4; ++j)
                reinterpret_cast<float4*>(dest)[dst*(Width/4)+j] =
                    reinterpret_cast<const float4*>(src)[i*(Width/4)+j];
        }
        else
        {
            for (int j = 0; j < Width; ++j) dest[dst*Width+j] = src[i*Width+j];
        }
    }
    template<bool InPlace, class State>
    static __device__ __forceinline__ void copyContactAge(State& s, const int i, const int dst)
    {
#define GPU_COPY_AGE(src, dest, value) (InPlace ? s.src : s.dest)[dst] = value;
        if constexpr (HasContactAge)
        {
            GPU_PARTICLE_FIELDS_SEPARATE_AGE(GPU_COPY_AGE)
        }
#undef GPU_COPY_AGE
    }
    template<bool InPlace, class State>
    static __device__ __forceinline__ void copy(State& s, const int i, const int dst)
    {
#define GPU_COPY_SCALAR(src, dest, value) (InPlace ? s.src : s.dest)[dst] = value;
        GPU_PARTICLE_FIELDS_CONTACT_SCALAR(GPU_COPY_SCALAR)
        if (s.coldWallSolidificationEnabled != 0)
        {
            if constexpr (Foam::gpuWall::HasColdHandles<State>::value)
            {
                (InPlace ? s.pColdHandle : s.compactPColdHandle)[dst] = s.pColdHandle[i];
                if constexpr (InPlace) s.pColdHandle[i] = -1;
            }
            else {
#define GPU_COPY_ARRAY(src, dest, width) \
            if constexpr (PackedCold1D) copyArray<width, true>(s.src, InPlace ? s.src : s.dest, i, dst); \
            else { for (int j = 0; j < width; ++j) (InPlace ? s.src : s.dest)[dst*width+j] = s.src[i*width+j]; }
            GPU_PARTICLE_FIELDS_COLD1D_ARRAY(GPU_COPY_ARRAY)
#undef GPU_COPY_ARRAY
            GPU_PARTICLE_FIELDS_COLD1D_SCALAR(GPU_COPY_SCALAR)
            }
        }
#undef GPU_COPY_SCALAR
    }
    template<class State>
    static __device__ __forceinline__ void clearPublished(State& s)
    {
        *s.wallBoundParticleCountDevice = 0;
    }
    template<bool InPlace, class State>
    static __device__ __forceinline__ void publish(State& s, const int dst)
    {
        if ((InPlace ? s.pStuck : s.compactPStuck)[dst] != Foam::gpuThermal::particleWallMobile)
            Foam::gpuWall::publishWallBoundParticleIndex(s, dst);
    }
};
