#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>
#include "PackingReception.H"

#define __device__
#define __forceinline__ inline

template<class T> T clampMin(T x,T y){ return std::max(x,y); }
template<class T> T clampRange(T x,T l,T h){ return std::min(std::max(x,l),h); }
struct PlaneComponent {
    std::vector<double> v;
    mutable unsigned reads=0;
    double operator[](int i) const { ++reads; return v.at(i); }
};
struct DeviceState {
    ugkp::PackingReception reception;
    int cellPlaneStart[1]{0}, cellPlaneCount[1]{6};
    double cellLength[1]{2}, Cx[1]{0},Cy[1]{0},Cz[1]{0};
    PlaneComponent planeNx{{1,-1,0,0,0,0}},planeNy{{0,0,1,-1,0,0}},planeNz{{0,0,0,0,1,-1}},planeD{{1,1,2,2,3,3}};
};
#include "operators/pointInsideCell.cuh"
using V=std::array<double,3>;
struct Result { bool inside; int plane; double t; unsigned loads; };
Result query(const DeviceState& s,const V& a,const V& b){
    const unsigned n=s.planeD.reads; int plane=-77;double t=-7.;
    bool inside=segmentEndpointInside(s,0,a[0],a[1],a[2],b[0],b[1],b[2],plane,t);
    return {inside,plane,t,s.planeD.reads-n};
}
void require(bool x,const char* error){if(!x){std::fprintf(stderr,"%s\n",error);std::exit(1);}}
int main(){
    DeviceState s{};
    ugkp::particleTracking::InteriorBounds box{};
    auto refresh=[&]{box=ugkp::particleTracking::buildInteriorBounds(s,0);s.reception.donorBounds=&box;};
    refresh();const V origin{0.,0.,0.};auto q=query(s,origin,{.8,1.5,2.5});
    require(q.inside && q.plane==-1 && q.t==1.,"长方体内部端点被误分类");
    if(q.loads){std::fprintf(stderr,"内部端点仍读取 %u 个跟踪平面，要求为 0\n",q.loads);return 1;}
    auto x=query(s,origin,{1.5,3.,0.});require(!x.inside && x.plane==2 && x.loads>=6,"多面穿越没有保留原命中次序");
    auto face=query(s,origin,{1.,0.,0.});require(face.inside&&face.loads>=6,"近面端点未走原容差路径");
    s.planeD.v[2]=1.;refresh();
    auto tie=query(s,origin,{2.,2.,0.});require(!tie.inside && tie.plane==0,"相交比例相同没有保留较早的面");
    auto within=query(s,origin,{1.+1e-9,0.,0.});require(within.inside && within.loads>=6,"几何面外但在原容差内的点没有回退");
    auto beyond=query(s,origin,{1.+3e-9,0.,0.});require(!beyond.inside && beyond.plane==0,"略超原容差的点被错误接受");
    s.planeD.v[0]=.25;refresh();
    auto moved=query(s,origin,{.8,0.,0.});require(!moved.inside && moved.plane==0,"移动面后复用了旧内盒");
    std::mt19937_64 rng(217);std::uniform_real_distribution<double> u(-1.,1.);
    unsigned helped=0,fall=0;int checked=0;
    for(int fixture=0;fixture<20;++fixture){
        const double offset=fixture%3==0?1e9:0.;s.Cx[0]=offset;s.Cy[0]=-offset;s.Cz[0]=offset;
        for(int p=0;p<6;++p){double n[3]={.16*u(rng),.16*u(rng),.16*u(rng)};n[p/2]=p%2?-1.:1.;
            s.planeNx.v[p]=n[0];s.planeNy.v[p]=n[1];s.planeNz.v[p]=n[2];
            s.planeD.v[p]=(n[0]*s.Cx[0]+n[1]*s.Cy[0]+n[2]*s.Cz[0])+(1.+(p/2));}
        refresh();
        for(int i=0;i<10000;++i){V a{s.Cx[0]+u(rng),s.Cy[0]+u(rng),s.Cz[0]+u(rng)}, b{s.Cx[0]+2.*u(rng),s.Cy[0]+3.*u(rng),s.Cz[0]+4.*u(rng)};
            s.reception.donorBounds=nullptr;auto old=query(s,a,b);s.reception.donorBounds=&box;auto newer=query(s,a,b);
            require(old.inside==newer.inside&&old.plane==newer.plane&&old.t==newer.t,"斜面/远坐标的结果与原遍历不同");
            ++checked; if(newer.loads)++fall;else ++helped;}
    }
    require(helped>0&&fall>0,"缺少快慢两条路径的覆盖");
    s.planeD.v[0]=std::numeric_limits<double>::quiet_NaN();refresh();
    require(query(s,origin,origin).loads>0,"未禁用含非有限平面的几何缓存");
    s.cellPlaneCount[0]=0;refresh();require(!box.contains(0.,0.,0.),"空单元错误持有安全内盒");
    std::printf("一致性检查 %d 个端点，快路径 %u，回退 %u\n",checked,helped,fall);
}
