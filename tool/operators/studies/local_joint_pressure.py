"""FP64 research only. No solver imports. OPENBLAS_NUM_THREADS=1 python3 -B local_joint_pressure.py"""
import numpy as np


def shrink(x, A, b, limit, tol=2e-13):
    """Each plane scales its positive contributors by the same ratio."""
    assert np.min(b) >= 0 and np.min(x) >= 0
    pos, neg = np.maximum(A, 0), np.maximum(-A, 0)
    for k in range(limit+1):
        lhs = pos @ x
        rhs = b + neg @ x
        bad = (lhs-rhs) > tol*np.maximum(lhs,rhs)
        if not np.any(bad):
            return x, k, False
        if k == limit:
            # A decrease can only hurt rows depending on negative entries.
            # Close that directed dependency before dropping helpful terms.
            while True:
                lost = np.any(pos[bad]>0,axis=0)
                more = np.any(neg[:,lost]>0,axis=1)
                if not np.any(more & ~bad): break
                bad |= more
            rhs = np.where(bad,b,lhs)
        f = np.minimum(1., np.divide(rhs, lhs, out=np.ones_like(b), where=lhs>0))
        x = x*np.where(pos>0, f[:,None], 1.).min(axis=0, initial=1.)
    return x, limit, True


def build(n, kind, seed):
    """Frozen 1-D or oblique pressure kicks. Extra rows model unpaid planes."""
    rng = np.random.default_rng(seed)
    c = np.arange(n)
    t = (c+1)%n
    if kind in ('dense','opposed'):
        t[:] = n
    nb = n+1
    mass = np.ones(n)
    fixed = np.zeros(nb)
    mobile = np.ones(nb)*2
    if kind == 'random':
        mass = rng.uniform(.2,2.,n)
        t = rng.integers(0,n+1,n)
        fixed = rng.uniform(0,1,nb)
        mobile = rng.uniform(.3,3.,nb)
    # One active and one passive population per source bed. Only mobile
    # populations carry kinetic energy. Fixed supports carry their impulse.
    passive = mobile.copy()
    mobile[c] += mass
    total = mobile+fixed
    velocity = np.zeros((n,2))
    velocity[:,0] = 1
    if kind in ('opposed','ring'):
        velocity[1::2,0] = -1
    if kind == 'random':
        velocity = rng.normal(size=(n,2))
    bed_v = np.zeros((nb,2))
    bed_v[c] += mass[:,None]*velocity/total[c,None]
    j = np.zeros((nb,n,2))
    work = np.zeros(n)
    cap = np.full(n,2.)
    if kind=='ring':
        # Frozen alternating normals. Pre-limit the projected impulse,
        # so the binding joint contribution is from the preceding bed.
        cap[:] = .5
        cap[0] = .015
    for i in range(n):
        targets = sorted({t[i],(t[i]+1)%nb}) if kind=='random' else [t[i]]
        for target in targets:
            relative = velocity[i]-bed_v[target]
            normal = relative / np.linalg.norm(relative)
            if kind=='random':
                a = rng.uniform(-.6,.6)
                normal = np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]) @ normal
            trial = .5*mass[i]*(normal@relative)*normal
            if kind=='ring':
                trial = mass[i]*min(normal@relative,cap[i])*normal
            j[target,i] += trial
            work[i] += relative@trial
    S = j.sum(axis=0)
    D = j[c]/total[c,None,None]
    D[c,c] -= S/mass[:,None]
    # Per-bed Gram matrices include recoil and direct velocity change.
    K = passive[:,None,None]*(j @ j.transpose(0,2,1))/total[:,None,None]**2
    K[c] += mass[:,None,None]*(D @ D.transpose(0,2,1))
    q = K.sum(axis=0).diagonal()
    step = np.minimum(1.,np.divide(work,q,out=np.ones_like(q),where=q>0))
    j *= step[None,:,None]
    D *= step[None,:,None]
    K *= step[None,:,None]*step[None,None,:]
    work *= step
    A = -np.einsum('ijk,ik->ij',D,velocity/np.linalg.norm(velocity,axis=1)[:,None])
    b = cap.copy()
    if kind=='random':
        A = np.vstack([A,np.einsum('ijk,ik->ij',D,rng.normal(size=(n,2)))])
        b = rng.uniform(0,1,2*n)
    return A,b,K,work,velocity,mass,D,j,total,passive,fixed

def study(n,kind,seed,signed,scale=1.):
    A,b,K,w,u,m,D,j,M,p,f = build(n,kind,seed)
    K *= scale
    w *= scale
    m *= scale
    j *= scale
    M *= scale
    p *= scale
    f *= scale
    # Absolute row sums are local to each bed. No component labels.
    h = abs(K).sum(axis=(0,2))
    if signed:
        # Each packet keeps nonnegative work after its share of the exact
        # signed quadratic form. Includes mixed terms from bed recoil.
        A = np.vstack((A,K.sum(axis=0)))
        b = np.r_[b,w]
        initial = np.ones_like(w)
    else:
        initial = np.minimum(1.,np.divide(w,h,out=np.ones_like(h),where=h>0))
    x,k,fallback = shrink(initial.copy(),A,b,64)
    reference = b+np.abs(A)@x
    assert x.min()>=0 and x.max()<=1 and np.all(A@x-b <= 5e-12*reference)
    order = np.random.default_rng(seed+71).permutation(n)
    y,_,_ = shrink(initial[order],A[::-1,order],b[::-1],64)
    perm = abs(x[order]-y).max()
    assert perm < 1e-10
    recoil = np.einsum('bij,i->bj',j,x)/M[:,None]
    dv = np.einsum('ijk,j->ik',D,x)
    p_err = np.linalg.norm(m@dv+(p+f)@recoil)
    loss = .5*(np.sum(m[:,None]*(u**2-(u+dv)**2))-np.sum(p[:,None]*recoil**2))
    gram = K.sum(axis=0)
    E = x@w-.5*x@gram@x
    if signed:
        e = x*(w-.5*(gram@x))
    else:
        e = x*w-.5*h*x*x
        # Redistribute the positive bound gap by pair, only to contributors.
        for bed,i,l in zip(*np.nonzero(np.triu(K,1))):
            value = K[bed,i,l]
            d = x[i]**2+x[l]**2
            if d==0: continue
            gap = .5*abs(value)*(x[i]-np.sign(value)*x[l])**2
            e[i] += gap*x[i]**2/d
            e[l] += gap*x[l]**2/d
    err = max(abs(loss-E),abs(e.sum()-E))
    energy_scale = .5*np.sum(m[:,None]*u*u)
    momentum_scale = np.sum(m*np.linalg.norm(u,axis=1))
    assert p_err<=1e-11*momentum_scale and err<=1e-11*energy_scale
    assert E>=-1e-12*(x@w) and loss>=-1e-12*energy_scale
    assert np.all(e>=-1e-12*x*w)
    # Uniform mathematical reference only. The dense/cancelling examples
    # need not run through the joint path in the actual solver.
    # Random graphs may be disconnected. No reference ratio reported there.
    ones = np.ones(n)
    row = A[:n]@ones
    cap = np.min(b[:n][row>0]/row[row>0],initial=1.)
    common = min(cap,w.sum()/gram.sum()) if gram.sum()>0 else cap
    return common,x.min(),np.mean(x),x.max(),k,int(fallback),p_err,err,perm,E,(x@w)/w.sum() if w.sum()>0 else 0.


if __name__ == '__main__':
    print('case,count,common,minimum,mean,maximum,iterations,fallback,p_abs,e_abs,permutation_abs,loss,accepted_work')
    for signed in (False,True):
        name = 'signed_' if signed else 'abs_'
        for kind in ['ring','dense','opposed']:
            print(name+kind,100,*study(100,kind,0,signed),sep=',')
        data = np.array([study(16,'random',i,signed) for i in range(256)])
        print(name+'random_bounds',256,'',data[:,1].min(),data[:,2].mean(),*data.max(axis=0)[3:10],data[:,10].mean(),sep=',')
        for kind,n in [('dense',100),('ring',100),('opposed',100),('random',16)]:
            ref = np.array(study(n,kind,0,signed))
            for scale in (1e-15,1e15):
                scaled = np.array(study(n,kind,0,signed,scale))
                assert np.allclose(scaled[[0,1,2,3,10]],ref[[0,1,2,3,10]],rtol=1e-11,atol=0)
                assert np.isclose(scaled[9]/scale,ref[9],rtol=1e-11,atol=0)
    # No finite iteration guarantee. With circular inequalities only zero is feasible.
    A = np.array([[1.,-.99,0.,0.],[-.99,1.,0.,0.],[0.,0.,1.,-1.],[0.,0.,0.,0.]])
    b = np.zeros(4)
    x,k,fallback = shrink(np.ones(4),A,b,64)
    assert fallback and np.array_equal(x,[0.,0.,1.,1.])
    print('cycle_and_independent_pair',4,'',x.min(),x.mean(),x.max(),k,int(fallback),0,0,0,'','',sep=',')
