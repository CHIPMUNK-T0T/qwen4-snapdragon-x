import sys,struct,os,numpy as np
def logits(p):
    o=[];z=os.path.getsize(p)
    with open(p,'rb') as f:
        while h:=f.read(4):
            n=f.read(struct.unpack('<I',h)[0]).decode(); ty,*ne=struct.unpack('<I4q',f.read(36)); c=ne[0]*ne[1]*ne[2]*ne[3]
            if n=='result_output': o.append(np.fromfile(f,'<f4',c).reshape(-1,ne[0]))
            else: f.seek(c*4,1)
    x=np.concatenate(o).astype('f8'); return x-np.logaddexp.reduce(x,axis=1,keepdims=True)
tok=[int(t) for t in open(sys.argv[1]).read().replace(',',' ').replace('[',' ').replace(']',' ').split()]; a0=int(sys.argv[2])
R=logits(sys.argv[3]); K={}
for p in sys.argv[3:]:
    x=logits(p); m=min(len(x),len(R),len(tok)-a0-1); k=(np.exp(R[:m])*(R[:m]-x[:m])).sum(1); nll=-x[np.arange(m),tok[a0+1:a0+1+m]]; K[p]=k,nll
    print(f"{os.path.basename(p):14s} n {m} KLD {k.mean():.4f} +- {k.std()/m**.5:.4f} median {np.median(k):.4f} top1 {(R[:m].argmax(1)==x[:m].argmax(1)).mean():.1%} NLL {nll.mean():.4f}")
a,b=K[sys.argv[-2]],K[sys.argv[-1]]
for i,n in enumerate(('KLD','NLL')): d=b[i]-a[i]; print(f"new - old {n} {d.mean():+.4f} +- {d.std()/len(d)**.5:.4f}")
