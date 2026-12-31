import struct,sys,re,numpy as np
S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8};F={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
class File:
    def __init__(s,path):
        f=open(path,"rb");f.read(8);nt,nk=struct.unpack("<QQ",f.read(16));s.meta={};s.at={}
        def st():return f.read(struct.unpack("<Q",f.read(8))[0]).decode("utf8","replace")
        def val(t):
            if t==8:return st()
            if t==9:
                a,n=struct.unpack("<IQ",f.read(12))
                if a==8:return [st() for _ in range(n)]
                return np.frombuffer(f.read(S[a]*n),"<"+F[a]).tolist() if n<9 else f.read(S[a]*n) and None
            return struct.unpack("<"+F[t],f.read(S[t]))[0]
        for _ in range(nk):k=st();s.meta[k]=val(struct.unpack("<I",f.read(4))[0])
        for _ in range(nt):
            n=st();d=struct.unpack("<I",f.read(4))[0];sh=struct.unpack(f"<{d}Q",f.read(8*d));t,o=struct.unpack("<IQ",f.read(12));s.at[n]=(sh,t,o)
        s.base=(f.tell()+31)//32*32;s.map=np.memmap(path,np.uint8,"r")
    def rows(s,n,a=0,b=None):
        sh,t,o=s.at[n];c=sh[0];r=int(np.prod(sh[1:])) if len(sh)>1 else 1;b=b or r;w={0:c*4,1:c*2,2:c//32*18,8:c//32*34}[t];o+=s.base
        d=np.asarray(s.map[o+a*w:o+b*w])
        if t==0:return d.view("<f4").reshape(b-a,c)
        if t==1:return d.view("<f2").astype("f4").reshape(b-a,c)
        d=d.reshape(-1,w//(c//32));k=d[:,:2].copy().view("<f2").astype("f4")
        if t==8:v=d[:,2:].view("i1").astype("f4")
        else:v=np.concatenate([d[:,2:]&15,d[:,2:]>>4],1).astype("f4")-8
        return (v*k).reshape(b-a,c)
class Steps:
    def __init__(s,file):
        s.f=file;s.fam=file.meta["general.architecture"];m=lambda k,d=None:file.meta.get(s.fam+"."+k,d);s.m=m
        s.heads=m("attention.head_count");s.kh=m("attention.head_count_kv");s.hw=m("attention.key_length") or m("embedding_length")//s.heads
        s.eps=m("attention.layer_norm_rms_epsilon");s.turn=m("rope.dimension_count") or s.hw;s.base=m("rope.freq_base",1e4)
    def embed(s,_,w):return np.concatenate([s.f.rows(w,t,t+1) for t in s.tokens])
    def multiply(s,x,w):
        y=x@s.f.rows(w).T;b=w.replace(".weight",".bias");return y+s.f.rows(b) if b in s.f.at else y
    def norm(s,x,w):
        g=s.f.rows(w)[0];y=x.reshape(len(x),-1,len(g));return (y/np.sqrt((y*y).mean(-1,keepdims=True)+s.eps)*g).reshape(x.shape)
    def unit(s,x,n):y=x.reshape(len(x),-1,n);return (y/np.sqrt(np.maximum((y*y).sum(-1,keepdims=True),0)+s.eps)).reshape(x.shape)
    def silu(s,x):return x*s.sigmoid(x)
    def sigmoid(s,x):return 1/(1+np.exp(-x))
    def softplus(s,x):return np.logaddexp(0,x)
    def exp(s,x):return np.exp(x)
    def add(s,x,y):return x+y
    def times(s,x,y):return x*y
    def split(s,x,*n):
        y=x.reshape(len(x),-1,sum(n));return [p.reshape(len(x),-1) for p in np.split(y,np.cumsum(n)[:-1],-1)]
    def rotate(s,x):
        y=x.reshape(len(x),-1,s.hw).copy();h=s.turn//2;a=np.arange(len(x))[:,None]*s.base**(-np.arange(h)/h);c,n=np.cos(a)[:,None],np.sin(a)[:,None]
        l,r=y[...,:h].copy(),y[...,h:2*h].copy();y[...,:h]=l*c-r*n;y[...,h:2*h]=r*c+l*n;return y.reshape(x.shape).astype("f4")
    def attend(s,q,k,v):
        n=len(q);t=lambda x:x.reshape(n,-1,s.hw).transpose(1,0,2);q,k,v=t(q),t(k),t(v);r=s.heads//s.kh;k,v=np.repeat(k,r,0),np.repeat(v,r,0)
        a=q@k.transpose(0,2,1)/s.hw**.5+np.triu(np.full((n,n),-np.inf,"f4"),1);a=np.exp(a-a.max(-1,keepdims=True));a/=a.sum(-1,keepdims=True)
        return (a@v).transpose(1,0,2).reshape(n,-1)
    def window(s,x,w):
        g=s.f.rows(w);z=np.concatenate([np.zeros((g.shape[1]-1,x.shape[1]),"f4"),x]);return sum(z[i:i+len(x)]*g[:,i] for i in range(g.shape[1]))
    def carry(s,q,k,v,a,b):
        H=a.shape[1];n=v.shape[1]//H;t=lambda x:x.reshape(len(x),-1,n);q,k,v=t(q),t(k),t(v);q,k=[np.repeat(y,H//y.shape[1],1) for y in(q,k)];M=np.zeros((H,n,n),"f4");o=[]
        for i in range(len(q)):
            M*=a[i][:,None,None];d=(v[i]-np.einsum("hjk,hk->hj",M,k[i]))*b[i][:,None];M+=d[:,:,None]*k[i][:,None,:];o.append(np.einsum("hjk,hk->hj",M,q[i])/n**.5)
        return np.stack(o).reshape(len(q),-1)
class Recipe:
    def __init__(s,path,steps):
        s.k=steps;s.let={};s.parts=[]
        for l in open(path):
            w=l.split()
            if not w or w[0]=="for":continue
            if w[0]=="let":s.let[w[1]]=eval(re.sub(r"[a-z_]+(\.[a-z_]+)+",lambda m:str(steps.m(m[0])),l.split("=")[1]),{},s.let)
            elif l[0]!=" ":s.parts.append((w,[]))
            else:s.parts[-1][1].append(w)
    def name(s,w,layer):
        for n in (w,w+".weight",f"blk.{layer}.{w}",f"blk.{layer}.{w}.weight"):
            if n in s.k.f.at:return n
    def play(s,lines,v,layer):
        for w in lines:
            e=w.index("=");step=w[e+1];a=[]
            for i,x in enumerate(w[e+2:]):
                n=s.name(x,layer)
                if x in v:a.append(v[x])
                elif n:a.append(n if step in("embed","multiply","norm","window") else s.k.f.rows(n)[0])
                else:a.append(eval(x,{},s.let))
            if step=="embed":a=[None]+a
            o=getattr(s.k,step)(*a);v.update(zip(w[:e],o if e>1 else [o]))
    def run(s,tokens):
        s.k.tokens=tokens;v={};L=s.k.m("block_count")-(s.k.m("nextn_predict_layers") or 0)
        for p,l in s.parts:
            if p[0]=="start":s.play(l,v,-1)
        for i in range(L):
            for p,l in s.parts:
                if p[0]=="layer" and (len(p)==1 or s.name(p[2],i)):s.play(l,v,i)
        for p,l in s.parts:
            if p[0]=="end":s.play(l,v,-1)
        n=s.name("output",-1) or s.name("token_embd",-1);R=s.k.f.at[n][0][1];best=np.full(len(tokens),-1e9);who=np.zeros(len(tokens),int)
        for a in range(0,R,16384):
            y=v["h"]@s.k.f.rows(n,a,min(R,a+16384)).T;j=y.argmax(1);t=y.max(1);w=t>best;best[w]=t[w];who[w]=j[w]+a
        return who
