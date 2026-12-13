#pragma once
#include "features.h"

struct Entry { int col; float p; };

struct Sparse {
    int nr=0,nc=0;
    vector<int> offsets;
    vector<Entry> cells;

    Sparse transpose() const {
        Sparse t{nc,nr,vector<int>(nc+1),vector<Entry>(cells.size())};
        for (auto e:cells) ++t.offsets[e.col+1];
        std::partial_sum(t.offsets.begin(),t.offsets.end(),t.offsets.begin());
        auto next=t.offsets;
        for (int i=0;i<nr;++i) for (int p=offsets[i];p<offsets[i+1];++p) {
            auto e=cells[p]; t.cells[next[e.col]++]={i,e.p};
        }
        return t;
    }
    void limitRows(int limit) {
        bool dense=false;
        for (int i=0;i<nr;++i) if (offsets[i+1]-offsets[i]>limit) {dense=true;break;}
        if (!dense) return;
        vector<Entry> selected;selected.reserve(min<size_t>(size_t(nr)*limit,cells.size()));
        vector<int> start(nr+1);
        for (int i=0;i<nr;++i) {
            auto begin=cells.begin()+offsets[i],end=cells.begin()+offsets[i+1];
            if (end-begin>limit) {
                std::nth_element(begin,begin+limit,end,[](Entry a,Entry b){
                    return a.p>b.p || (a.p==b.p && a.col<b.col);
                });
                end=begin+limit;std::sort(begin,end,[](Entry a,Entry b){return a.col<b.col;});
            }
            selected.insert(selected.end(),begin,end);start[i+1]=selected.size();
        }
        cells.swap(selected);offsets.swap(start);
    }
    float confidence() const {
        float s=0;
        for (int i=0;i<nr;++i) {
            float best=0;
            for (int p=offsets[i];p<offsets[i+1];++p) best=max(best,cells[p].p);
            s+=best;
        }
        return min(1.f,s/max(1,min(nr,nc)));
    }
};

struct Signals {
    vector<Column> cs,logodds;
    PackedEmbedding embed;
};

inline Signals makeSignals(const Sequence &s,const ContextLibrary &c) {
    Signals p;
    p.cs=c.predict(s);
    p.logodds=p.cs;
    for (auto &row:p.logodds) for (int t=0;t<20;++t)
        row[t]=std::log(max(0.0001f,row[t])/bg[t]);
    return p;
}

struct Scoring {
    float emb=2.8f;
    float embOffset=0.14f;
    float ctx=0.65f;
    float overlap=0.35f;
    float bias=0.08f;
    float temperature=1.05f;
    float gap=7.8f;
    float extend=.58f;
    float longGap=12.f;
    float longExt=.1f;
    float endOpen=2.6f;
    float endExt=.15f;
    float cut=0.008f;
};

inline vector<float> emissions(const Sequence &a,const Sequence &b,
                         const Signals &pa,const Signals &pb,const Scoring &cfg) {
    int m=a.aa.size(),n=b.aa.size();
    int width=pa.embed.width;
    vector<float> out(size_t(m)*n);
    for (int i=0;i<m;++i) {
        int ac=a.aa[i];
        array<float,20> odds;
        for (int k=0;k<20;++k) odds[k]=pa.cs[i][k]/bg[k];
        for (int j=0;j<n;++j) {
            int bc=b.aa[j];
            float base=ac<20 && bc<20 ? 0.346574f*blosum[ac][bc] : -0.1f;
            float context=0.5f*(pa.logodds[i][bc]+pb.logodds[j][ac]);
            float overlap=0;
            for (int k=0;k<20;++k) overlap+=odds[k]*pb.cs[j][k];
            float s=(1-cfg.ctx)*base+cfg.ctx*context+cfg.overlap*std::log(max(0.01f,overlap));
            if (width) {
                int dot=embeddingDot(pa.embed.bytes.data()+size_t(i)*width,
                                     pb.embed.bytes.data()+size_t(j)*width,width,pb.embed.compensation[j]);
                float similarity=dot*pa.embed.norm[i]*pb.embed.norm[j];
                s+=cfg.emb*(similarity-cfg.embOffset);
            }
            out[size_t(i)*n+j]=std::exp((s+cfg.bias)/cfg.temperature);
        }
    }
    return out;
}

inline Sparse mixSparse(const Sparse &a,const Sparse &b,float fraction,float cut) {
    Sparse out{a.nr,a.nc,vector<int>(a.nr+1),{}};
    for (int i=0;i<a.nr;++i) {
        int x=a.offsets[i],y=b.offsets[i];
        while (x<a.offsets[i+1] || y<b.offsets[i+1]) {
            int ax=x<a.offsets[i+1] ? a.cells[x].col : a.nc;
            int by=y<b.offsets[i+1] ? b.cells[y].col : b.nc;
            int j=min(ax,by); float val=0;
            if (ax==j) val+=(1-fraction)*a.cells[x++].p;
            if (by==j) val+=fraction*b.cells[y++].p;
            if (val>=cut) out.cells.push_back({j,val});
        }
        out.offsets[i+1]=out.cells.size();
    }
    return out;
}

struct GapModel {
    double open,ext,openLong,extLong;
    vector<double> endA,endB;
    GapModel(int m,int n,const Scoring &s) {
        open=std::exp(-s.gap/s.temperature); ext=std::exp(-s.extend/s.temperature);
        openLong=std::exp(-s.longGap/s.temperature); extLong=std::exp(-s.longExt/s.temperature);
        auto flank=[&](int l) {
            vector<double> p(l+1,1);
            for (int x=1;x<=l;++x)
                p[x]=std::exp(-(s.endOpen+(x-1)*double(s.endExt))/s.temperature);
            return p;
        };
        endA=flank(m); endB=flank(n);
    }
};

// Both passes have identical recurrences. A row scale is shared by all
// states. Forward match weights are retained; the reverse pass emits the
// marginals while its row is still in cache.
inline Sparse pairPosterior(const vector<float>& emit,int m,int n,const Scoring &cfg) {
    Sparse out{m,n,vector<int>(m+1),{}};
    if (!m || !n) return out;
    GapModel g(m,n,cfg);
    vector<double> fwd(size_t(m)*n),logScale(m);
    vector<double> h(n+1),v(n+1),vl(n+1),matches(n+1);
    double logPartition=0;
    vector<vector<Entry>> rows(m);
    for (int reverse=0;reverse<=1;++reverse) {
        std::fill(h.begin(),h.end(),0.);
        std::fill(v.begin(),v.end(),0.);
        std::fill(vl.begin(),vl.end(),0.);
        std::fill(matches.begin(),matches.end(),0.);
        double logUnit=0,invUnit=1,z=0;
        for (int r=0;r<m;++r) {
            int i=reverse ? m-1-r : r;
            const float *em=emit.data()+size_t(i)*n;
            double *fw=fwd.data()+size_t(i)*n;
            double diag=0,last=0,y=0,yl=0,peak=0,rowEnd=0;
            double start=g.endA[r]*invUnit;
            for (int k=0;k<n;++k) {
                int j=reverse ? n-1-k : k;
                double match=(diag+start*g.endB[k])*em[j];
                int x=k+1;
                diag=h[x];
                double prev=matches[x];
                v[x]=g.open*prev+g.ext*v[x];
                vl[x]=g.openLong*prev+g.extLong*vl[x];
                y=g.open*last+g.ext*y;
                yl=g.openLong*last+g.extLong*yl;
                h[x]=match+v[x]+vl[x]+y+yl;
                matches[x]=last=match;
                peak=max(peak,h[x]);
                if (!reverse) {
                    fw[j]=match;
                    rowEnd+=match*g.endB[n-1-k];
                }
            }
            if (!reverse) {
                logScale[i]=logUnit;
                z+=rowEnd*g.endA[m-1-r];
            } else {
                double exponent=logScale[i]+logUnit-logPartition;
                double factor=std::exp(min(700.,exponent));
                for (int j=0;j<n;++j) {
                    double p=(fw[j]*factor)*matches[n-j]/em[j];
                    if (exponent>700. && fw[j]>0 && matches[n-j]>0)
                        p=std::exp(std::log(fw[j])+std::log(matches[n-j])+exponent)/em[j];
                    if (p>=cfg.cut) rows[i].push_back({j,float(min(1.,p))});
                }
            }
            // Powers of two keep the scalings exact, and infrequent scaling
            // avoids a second pass over most rows.
            if (peak>1e70 || (peak>0 && peak<1e-70 && logUnit>0)) {
                int exponent=std::ilogb(peak);
                double scale=std::ldexp(1.,-exponent);
                logUnit+=exponent*0.69314718055994530942;
                invUnit=std::exp(-logUnit);
                for (int x=1;x<=n;++x) {
                    h[x]*=scale; v[x]*=scale; vl[x]*=scale; matches[x]*=scale;
                }
                z*=scale;
            }
        }
        if (!reverse) logPartition=std::log(max(z,1e-300))+logUnit;
    }
    for (int i=0;i<m;++i) {
        out.cells.insert(out.cells.end(),rows[i].begin(),rows[i].end());
        out.offsets[i+1]=out.cells.size();
    }
    return out;
}
