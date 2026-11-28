"""CPU intrinsic adapter checks the actual CUDA team API; no CUDA target executes."""
from pathlib import Path
import subprocess
import pytest
from validation.tools.paths import SOURCE_ROOT

CPP=r"""
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <type_traits>
#include "common/GpuPrecisionTypes.H"
using ScalarBits = std::conditional_t<sizeof(GpuReal)==4,std::uint32_t,std::uint64_t>;
#include <thread>
#include <vector>
struct Barrier{std::mutex mutex;std::condition_variable cv;int count=0,generation=0;
 void wait(){std::unique_lock<std::mutex> lock(mutex);int g=generation;
  if(++count==32){count=0;++generation;cv.notify_all();}else cv.wait(lock,[&]{return g!=generation;});}} barrier;
struct Index{int x;};thread_local Index threadIdx{};
thread_local bool ordered=false;thread_local int explicitBarriers=0;
int flags[32]{},flag=0,integer=0,workspace[32]{};ScalarBits scalar=0;
void __syncwarp(unsigned mask){assert(mask==0xffffffffu);++explicitBarriers;barrier.wait();ordered=true;}
void requireOrder(unsigned mask){assert(mask==0xffffffffu&&ordered);ordered=false;}
int __all_sync(unsigned mask,int value){requireOrder(mask);flags[threadIdx.x]=value;barrier.wait();
 if(threadIdx.x==0){flag=1;for(int i=0;i<32;++i)flag=flag&&flags[i];}barrier.wait();int out=flag;barrier.wait();return out;}
int __shfl_sync(unsigned mask,int value,int leader,int width=32){assert(width==32);requireOrder(mask);assert(leader==0);
 if(threadIdx.x==0)integer=value;barrier.wait();int out=integer;barrier.wait();return out;}
GpuReal __shfl_sync(unsigned mask,GpuReal value,int leader,int width=32){assert(width==32);requireOrder(mask);assert(leader==0);
 if(threadIdx.x==0)std::memcpy(&scalar,&value,sizeof(value));barrier.wait();GpuReal out;std::memcpy(&out,&scalar,sizeof(out));barrier.wait();return out;}
GpuReal shuffleValues[32]{};
GpuReal __shfl_down_sync(unsigned mask,GpuReal value,int delta,int width=32){
 assert(mask==0xffffffffu&&width==32);shuffleValues[threadIdx.x]=value;barrier.wait();
 const GpuReal result=shuffleValues[threadIdx.x+delta<32?threadIdx.x+delta:threadIdx.x];
 barrier.wait();return result;
}
#define __device__
#include "common/gasWall/WallCudaTeam.cuh"
int main(){using ugkwp::gaswall::detail::CudaWallTeam;static_assert(CudaWallTeam::width==32,"one full warp");
 std::vector<std::thread> threads;
 for(int lane=0;lane<32;++lane)threads.emplace_back([lane]{threadIdx.x=lane;CudaWallTeam team;
  assert(team.rank()==lane&&team.size()==32&&team.leader()==(lane==0));
  for(int phase=0;phase<40;++phase){workspace[lane]=phase*32+lane;
   assert(team.all(phase%2==0||lane!=7)==(phase%2==0));
   for(int j=0;j<32;++j)assert(workspace[j]==phase*32+j);
   assert(team.broadcast(lane==0?(phase%2==0):(phase%2!=0))==(phase%2==0));

   const GpuReal nan=std::numeric_limits<GpuReal>::quiet_NaN();
   ScalarBits nanBits;std::memcpy(&nanBits,&nan,sizeof(nanBits));
   const ScalarBits signBit=ScalarBits(1)<<(std::numeric_limits<ScalarBits>::digits-1);
   const ScalarBits expected=phase%2?signBit:(nanBits|ScalarBits(0x123));
   const ScalarBits supplied=lane==0?expected:ScalarBits(0);GpuReal value;
   std::memcpy(&value,&supplied,sizeof(value));value=team.broadcast(value);
   ScalarBits actual;std::memcpy(&actual,&value,sizeof(actual));assert(actual==expected);
   team.sync();ordered=false;
  }assert(explicitBarriers==160);
 });for(auto& t:threads)t.join();}
"""

def test_actual_warp_team_contract_with_cpu_intrinsic_adapter(tmp_path):
    source=tmp_path/'warp.cpp';source.write_text(CPP);exe=tmp_path/'warp'
    build=subprocess.run(['g++','-std=c++17','-Werror','-O2','-pthread','-I'+str(SOURCE_ROOT),'-I'+str(SOURCE_ROOT/'common'),str(source),'-o',str(exe)],capture_output=True,text=True)
    assert build.returncode==0,build.stderr
    result=subprocess.run([str(exe)],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stdout+result.stderr

@pytest.mark.parametrize('primitive',[
    'sync();return __all_sync(mask,int(value))!=0;',
    'sync();return __shfl_sync(mask,int(value),0)!=0;',
    'sync();return __shfl_sync(mask,value,0);',
])
def test_adapter_rejects_missing_workspace_ordering(tmp_path,primitive):

    root=tmp_path/'mutant'
    relative=Path('common/gasWall/WallCudaTeam.cuh')
    header=root/relative
    header.parent.mkdir(parents=True)
    text=(SOURCE_ROOT/relative).read_text()
    assert text.count(primitive)==1
    header.write_text(text.replace(primitive,primitive.replace('sync();','')))
    source=tmp_path/'mutant.cpp';source.write_text(CPP);exe=tmp_path/'mutant-probe'
    build=subprocess.run(['g++','-std=c++17','-Werror','-O2','-pthread','-I'+str(root),'-I'+str(SOURCE_ROOT),'-I'+str(SOURCE_ROOT/'common/gasWall'),str(source),'-o',str(exe)],capture_output=True,text=True)
    assert build.returncode==0,build.stderr
    result=subprocess.run([str(exe)],capture_output=True,text=True,timeout=30)
    assert result.returncode!=0
    assert 'ordered' in result.stderr
