// nvcc -std=c++17 -O2 -Icommon tool/operators/TaskDispatch.cu -o <test>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include "CsrPersistentQueue.cuh"
#include "wall/GpuWallContactDirectory.cuh"

static void check(cudaError_t e)
{
    if (e!=cudaSuccess) { std::fprintf(stderr,"%s\n",cudaGetErrorString(e)); std::exit(2); }
}
static void require(bool ok)
{
    if (!ok) { std::fprintf(stderr,"task directory mismatch\n"); std::exit(1); }
}

struct Directory
{
    int *cursor,*entries;
    int particleCapacity;
    int *wallBoundParticleCountDevice,*wallBoundParticleIndex,*csrHeavyTaskCursor;
};

struct Operation
{
    int* prepared;
    __device__ bool prepare(Directory&,int index)
    {
        *prepared=index;
        return index%5!=1;
    }
    __device__ void execute(Directory& d,int index)
    {
        atomicAdd(d.entries+index,*prepared==index ? 1 : -1);
    }
};

__global__ void consume(Directory d,int count)
{
    __shared__ int prepared;
    Operation op{&prepared};
    runCsrPersistentQueue(d,count,op);
}

__global__ void publish(Directory d,int count)
{
    const int thread=blockIdx.x*blockDim.x+threadIdx.x;
    const int first=thread/warpSize*warpSize;
    if (first>=count) return;
    const int n=min(count-first,warpSize);
    const int begin=GpuTaskCursor{d.cursor}.reserveWarp(n);
    if (thread<count)
    {
        d.entries[begin+thread%warpSize]=thread;
        if (thread%3!=0) Foam::gpuWall::publishWallBoundParticleIndex(d,thread);
    }
}

__global__ void publishSparse(Directory d,int count)
{
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const bool emit=i<count && i%3!=0;
    const unsigned active=__ballot_sync(0xffffffffu,emit);
    if (emit) d.wallBoundParticleIndex[GpuTaskCursor{d.wallBoundParticleCountDevice}.reserveLane(active)]=i;
}

int main()
{
    constexpr int cap=65537;
    int* p;
    check(cudaMalloc(&p,(2*cap+4)*sizeof(int)));
    Directory d{p,p+2,cap,p+1,p+cap+3,p};
    std::vector<int> data(2*cap+4);
    for (int n : {0,1,31,32,33,255,256,257,1023,1024,cap})
    {
        check(cudaMemset(p,0xff,data.size()*sizeof(int)));
        check(cudaMemset(p,0,2*sizeof(int)));
        publish<<<std::max(1,(n+255)/256),256>>>(d,n);
        check(cudaMemcpy(data.data(),p,data.size()*sizeof(int),cudaMemcpyDeviceToHost));
        std::vector<int> wall;
        for (int k=0;k<n;++k) if (k%3) wall.push_back(k);
        require(data[0]==n && data[1]==int(wall.size()));
        auto it=data.begin()+2, bound=it+cap+1;
        std::sort(it,it+n);
        std::sort(bound,bound+wall.size());
        require(std::equal(wall.begin(),wall.end(),bound));
        for (int i=0;i<n;++i) require(it[i]==i);
        require(it[n]==-1 && bound[wall.size()]==-1);
        check(cudaMemset(p+1,0,sizeof(int)));
        check(cudaMemset(d.wallBoundParticleIndex,0xff,(cap+1)*sizeof(int)));
        publishSparse<<<std::max(1,(n+255)/256),256>>>(d,n);
        check(cudaMemcpy(data.data(),p,data.size()*sizeof(int),cudaMemcpyDeviceToHost));
        require(data[1]==int(wall.size()) && bound[wall.size()]==-1);
        std::sort(bound,bound+wall.size());
        require(std::equal(wall.begin(),wall.end(),bound));
        for (int blocks : {1,7,128})
        {
            check(cudaMemset(d.entries,0,n*sizeof(int)));
            check(resetCsrPersistentQueue(&d));
            consume<<<blocks,128>>>(d,n);
            check(cudaMemcpy(data.data(),p,(n+3)*sizeof(int),cudaMemcpyDeviceToHost));
            require(data[0]==n+blocks && it[n]==-1);
            for (int i=0;i<n;++i) require(it[i]==(i%5==1 ? 0 : 128));
        }
    }
    check(cudaFree(p));
    std::puts("PASS: 11 directories, 33 block queues, sparse wall entries and tail guards");
}
