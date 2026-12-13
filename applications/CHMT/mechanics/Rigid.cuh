// Components with fewer than three noncollinear fixed points only.
__device__ inline V rigid(const double* q,V arm){
    V t={q[0],q[1],q[2]},r={q[3],q[4],q[5]};
    return t+cross(r,arm);
}
__device__ inline V armAt(Mesh m,Body b,int i){return (m.reference[i]-b.center)/b.radius;}
__device__ inline double candidate(Mesh m,Body b,Mode& mode,int rank,int phase,int key,double* q){
    int i=m.members[key/3],row=m.row[i],root=m.rep[row];bool tie=i!=root;
    V arm=tie?(m.reference[i]-m.reference[root])/b.radius:armAt(m,b,i);
    M block=tie?diag(1):phase?m.project[row]:diag(1)-m.project[row];
    V v=block*axis(key%3),spin=cross(arm,v);if(tie)v={};
    q[0]=v.x;q[1]=v.y;q[2]=v.z;q[3]=spin.x;q[4]=spin.y;q[5]=spin.z;
    for(int pass=0;pass<2;++pass)for(int j=0;j<rank;++j){
        double a=0;for(int d=0;d<6;++d)a+=q[d]*mode.q[j][d];
        for(int d=0;d<6;++d)q[d]-=a*mode.q[j][d];
    }
    double a=0;for(int d=0;d<6;++d)a+=q[d]*q[d];return a;
}
__global__ void rigidBasis(Mesh m){
    const Body body=m.body[blockIdx.x];Mode& mode=m.mode[blockIdx.x];
    __shared__ double norm[128];__shared__ int arg[128];
    int rank=0,t=threadIdx.x;
    for(int phase=0;phase<2;++phase){
        for(;rank<6;++rank){
            double best=1e-18;int idx=-1;
            for(int k=body.start+t;k<body.end;k+=blockDim.x){
                int i=m.members[k];if(phase&&i!=m.rep[m.row[i]])continue;
                for(int j=0;j<3;++j){
                    double q[6];double n=candidate(m,body,mode,rank,phase,3*k+j,q);
                    if(n>best){best=n;idx=3*k+j;}
                }
            }
            norm[t]=best;arg[t]=idx;__syncthreads();
            for(int d=blockDim.x/2;d;d/=2){
                if(t<d&&norm[t+d]>norm[t]){norm[t]=norm[t+d];arg[t]=arg[t+d];}
                __syncthreads();
            }
            const int key=arg[0];__syncthreads();
            if(key<0)break;
            if(t==0){
                double n=candidate(m,body,mode,rank,phase,key,mode.q[rank]);
                for(double& a:mode.q[rank])a/=sqrt(n);
                if(phase)blockDirection(m.project[m.row[m.members[key/3]]],axis(key%3));
            }
            __syncthreads();
        }
        if(!phase&&t==0)mode.fixed=rank;
        __syncthreads();
    }
    if(rank!=6){if(!t){mode.fixed=6;fail(m.report,6);}return;}
    // Orthonormalize free modes in the nodal displacement norm, for gauge removal.
    for(int j=mode.fixed;j<6;++j)for(int k=mode.fixed;k<=j;++k){
        double sum=0;
        for(int l=body.start+t;l<body.end;l+=blockDim.x){
            V arm=armAt(m,body,m.members[l]);
            sum+=dot(rigid(mode.q[j],arm),rigid(mode.q[k],arm));
        }
        V result=reduce({sum,0,0});
        if(!t)for(int d=0;d<6;++d){
            if(k==j)mode.q[j][d]/=sqrt(result.x);
            else mode.q[j][d]-=result.x*mode.q[k][d];
        }
        __syncthreads();
    }
}
template<bool fit> __global__ void rigidProjection(Mesh m,System s){
    const Body b=m.body[blockIdx.x];const Mode& mode=m.mode[blockIdx.x];
    if(mode.fixed==6)return;
    __shared__ double coeff[6];
    for(int j=mode.fixed;j<6;++j){
        double sum=0,scale=0;
        for(int k=b.start+threadIdx.x;k<b.end;k+=blockDim.x){
            int i=m.members[k],r=m.row[i];
            if(!fit&&i!=m.rep[r])continue;
            V a=rigid(mode.q[j],armAt(m,b,i)),v=fit?s.x[r]:s.z[r];
            sum+=dot(a,v);scale+=mag(a)*mag(v);
        }
        V result=reduce({sum,scale,0});
        if(!threadIdx.x){
            coeff[j]=result.x;
            if(!fit&&fabs(result.x)>1e-6*result.y)fail(m.report,7);
        }
    }
    __syncthreads();
    if(fit)for(int k=b.start+threadIdx.x;k<b.end;k+=blockDim.x){
        int i=m.members[k],r=m.row[i];
        V v=s.x[r];for(int j=mode.fixed;j<6;++j)v-=rigid(mode.q[j],armAt(m,b,i))*coeff[j];
        if(m.axis>=0){V n=axis(m.axis);v-=n*dot(n,v);}
        // Retain the gauge-fixed PCG solution as the next initial guess.
        const V x=m.reference[i]+v;
        m.elasticU[i]=v;m.endpoint[i]={x.x,x.y,x.z};
    }
}
