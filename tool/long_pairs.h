#pragma once
#include "pairs.h"
#include "band.h"

inline vector<pair<int,int>> bestAnchors(const Sparse& p,const vector<int>* mapA=nullptr,
                                       const vector<int>* mapB=nullptr) {
    vector<pair<int,int>> raw;
    for (int i=0;i<p.nr;++i) {
        Entry best{-1,.12f};
        for (int t=p.offsets[i];t<p.offsets[i+1];++t) if (p.cells[t].p>best.p) best=p.cells[t];
        if (best.col>=0) raw.emplace_back(1+(mapA ? (*mapA)[i] : i),
                                         1+(mapB ? (*mapB)[best.col] : best.col));
    }
    return increasingChain(raw);
}

// Same partition function as the unrestricted calculation, with paths
// confined to a word-seeded corridor. Arrays only retain visited cells.
inline Sparse corridorPosterior(const Sequence& a,const Sequence& b,const Signals& pa,
                                const Signals& pb,const Scoring& cfg) {
    int m=a.aa.size(),n=b.aa.size();
    auto anchors=wordAnchors(a.aa,b.aa);
    int radius=max(28,min(200,2500000/max(1,m)));
    Band band(m,n,anchors,radius);
    vector<float> emission(band.offset.back());
    vector<double> fwd(band.offset.back()),logScale(m);
    for (int i=1;i<=m;++i) {
        int ac=a.aa[i-1]; Column odds{};
        for (int t=0;t<20;++t) odds[t]=pa.cs[i-1][t]/bg[t];
        for (int j=max(1,band.low[i]);j<=band.high[i];++j) {
            int bc=b.aa[j-1];
            float base=ac<20 && bc<20 ? .346574f*blosum[ac][bc] : -.1f;
            float cond=.5f*(pa.logodds[i-1][bc]+pb.logodds[j-1][ac]),overlap=0;
            for (int k=0;k<20;++k) overlap+=odds[k]*pb.cs[j-1][k];
            float s=(1-cfg.ctx)*base+cfg.ctx*cond+cfg.overlap*std::log(max(.01f,overlap))+cfg.bias;
            if (pa.embed.width && pb.embed.width==pa.embed.width) {
                int w=pa.embed.width;
                int v=embeddingDot(pa.embed.bytes.data()+size_t(i-1)*w,pb.embed.bytes.data()+size_t(j-1)*w,
                                   w,pb.embed.compensation[j-1]);
                s+=cfg.emb*(v*pa.embed.norm[i-1]*pb.embed.norm[j-1]-cfg.embOffset);
            }
            emission[band.index(i,j)]=std::exp(s/cfg.temperature);
        }
    }
    GapModel g(m,n,cfg);
    vector<double> h(n+2),v(n+2),vl(n+2),match(n+2);
    double logZ=0;
    vector<vector<Entry>> result(m);
    for (int reverse=0;reverse<=1;++reverse) {
        int dir=reverse ? -1 : 1,prevLo=1,prevHi=0;
        double logUnit=0,invUnit=1,z=0;
        for (int step=0;step<m;++step) {
            int i=reverse ? m-step : step+1;
            int lo=max(1,band.low[i]),hi=band.high[i];
            int start=reverse ? hi : lo,stop=reverse ? lo-1 : hi+1;
            int x=start-dir;
            double diag=(x>=prevLo && x<=prevHi) ? h[x] : 0;
            double y=0,yl=0,last=0,rowEnd=0,peak=0;
            double begin=g.endA[step]*invUnit;
            for (int j=start;j!=stop;j+=dir) {
                bool old=j>=prevLo && j<=prevHi;
                int col=reverse ? n-j : j-1;
                size_t cell=band.index(i,j);
                double t=(diag+begin*g.endB[col])*emission[cell];
                diag=old ? h[j] : 0;
                v[j]=old ? g.open*match[j]+g.ext*v[j] : 0;
                vl[j]=old ? g.openLong*match[j]+g.extLong*vl[j] : 0;
                y=g.open*last+g.ext*y;yl=g.openLong*last+g.extLong*yl;
                h[j]=t+v[j]+vl[j]+y+yl;
                match[j]=last=t;
                peak=max(peak,h[j]);
                if (!reverse) {fwd[cell]=t;rowEnd+=t*g.endB[n-1-col];}
            }
            if (reverse) {
                double exponent=logScale[i-1]+logUnit-logZ;
                double factor=std::exp(std::clamp(exponent,-740.,700.));
                for (int j=lo;j<=hi;++j) {
                    auto cell=band.index(i,j);
                    double p=fwd[cell]*factor*match[j]/emission[cell];
                    if ((exponent>700. || exponent< -740.) && fwd[cell]>0 && match[j]>0)
                        p=std::exp(std::log(fwd[cell])+std::log(match[j])+exponent)/emission[cell];
                    if (p>=cfg.cut) result[i-1].push_back({j-1,float(min(1.,p))});
                }
            } else {logScale[i-1]=logUnit;z+=rowEnd*g.endA[m-1-step];}
            if (peak>1e70 || (peak>0 && peak<1e-70 && logUnit>0)) {
                int exponent=std::clamp(std::ilogb(peak),-225,500);
                double scale=std::ldexp(1.,-exponent);
                logUnit+=exponent*.69314718055994530942;invUnit=std::exp(-logUnit);
                for (int j=lo;j<=hi;++j) {h[j]*=scale;v[j]*=scale;vl[j]*=scale;match[j]*=scale;}
                z*=scale;
            }
            prevLo=lo;prevHi=hi;
        }
        if (!reverse) logZ=std::log(max(z,1e-300))+logUnit;
    }
    Sparse out{m,n,vector<int>(m+1),{}};
    for (int i=0;i<m;++i) {
        out.cells.insert(out.cells.end(),result[i].begin(),result[i].end());
        out.offsets[i+1]=out.cells.size();
    }
    return out;
}
