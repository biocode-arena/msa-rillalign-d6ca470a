#pragma once
#include "spatial_fit.h"

struct NearCell {array<int,4> id{-1,-1,-1,-1};array<float,4> sq{1e9f,1e9f,1e9f,1e9f};};

struct VoxelGrid {
    Point low;
    int nx=0,ny=0,nz=0,begin=0,end=0;
    float step=2.8f,inv=1.f/2.8f;
    vector<NearCell> cells;
    VoxelGrid(const vector<Frame>& f,int start,int stop):begin(start),end(stop) {
        if (start==stop) return;
        Point high=low=f[start].pos;
        for (int i=start;i<stop;++i) {
            Point x=f[i].pos;
            low={min(low.x,x.x),min(low.y,x.y),min(low.z,x.z)};
            high={max(high.x,x.x),max(high.y,x.y),max(high.z,x.z)};
        }
        low=low-Point{8,8,8}; high=high+Point{8,8,8};
        for (;;) {
            inv=1.f/step;auto delta=(high-low)*inv;
            nx=int(delta.x)+2;ny=int(delta.y)+2;nz=int(delta.z)+2;
            if (size_t(nx)*ny*nz<=210000) break;
            step*=1.2f;
        }
        cells.resize(size_t(nx)*ny*nz);
        int rad=int(8*inv)+1;
        for (int i=start;i<stop;++i) {
            auto p=(f[i].pos-low)*inv;
            int xx=int(p.x+0.5f),yy=int(p.y+0.5f),zz=int(p.z+0.5f);
            for (int x=max(0,xx-rad);x<=min(nx-1,xx+rad);++x)
                for (int y=max(0,yy-rad);y<=min(ny-1,yy+rad);++y) {
                    float xy=(x-p.x)*(x-p.x)+(y-p.y)*(y-p.y);
                    for (int z=max(0,zz-rad);z<=min(nz-1,zz+rad);++z) {
                        float sq=xy+(z-p.z)*(z-p.z);
                        auto &c=cells[(size_t(x)*ny+y)*nz+z];
                        if (sq>=c.sq.back() || sq>64.f*inv*inv) continue;
                        int k=3;
                        for (;k>0 && c.sq[k-1]>sq;--k) {c.sq[k]=c.sq[k-1];c.id[k]=c.id[k-1];}
                        c.sq[k]=sq; c.id[k]=i;
                    }
                }
        }
    }
    const NearCell* nearest(Point p) const {
        p=(p-low)*inv;
        int x=int(std::floor(p.x+0.5f)),y=int(std::floor(p.y+0.5f)),z=int(std::floor(p.z+0.5f));
        if (unsigned(x)>=unsigned(nx) || unsigned(y)>=unsigned(ny) || unsigned(z)>=unsigned(nz)) return nullptr;
        return &cells[(size_t(x)*ny+y)*nz+z];
    }
};

inline vector<VoxelGrid> voxelize(const vector<Frame>& f) {
    vector<VoxelGrid> out;
    for (int lo=0;lo<int(f.size());) {
        int hi=lo+1;while (hi<int(f.size()) && f[hi].segment==f[lo].segment) ++hi;
        out.emplace_back(f,lo,hi);lo=hi;
    }
    return out;
}

struct ChainState {float value=0;int trace=-1;};
struct ChainPoint { Landmark anchor; int prev; };
struct StructureHit {Transform transform; float score=0;vector<Landmark> trace;};

// Find the highest-scoring ordered subset of spatial neighbors under a
// candidate transform. Delaying updates until all neighbors of a query site
// have been seen gives strict monotonicity in both chains.
inline StructureHit spatialChain(const vector<Frame>& a,const vector<Frame>& b,int begin,int end,
                                const VoxelGrid& grid,const Transform& t,int skip,bool traceback,
                                const vector<float>& support) {
    int n=grid.end-grid.begin;
    vector<ChainState> fenwick(n+1);
    vector<ChainPoint> path;
    if (traceback) path.reserve((end-begin)*2);
    ChainState best;
    for (int i=begin+skip/2;i<end;i+=skip) {
        Frame f=rotateFrame(a[i],t);
        auto cell=grid.nearest(f.pos); if (!cell) continue;
        array<ChainState,4> states{};
        for (int k=0;k<4 && cell->id[k]>=0;++k) {
            int j=cell->id[k];float score=match3d(f.pos,f,b[j],18.f)-0.19f;
            if (score<=0) continue;
            score*=support[size_t(i)*b.size()+j];
            ChainState pred;
            for (int p=j-grid.begin;p>0;p-=p&-p) if (fenwick[p].value>pred.value) pred=fenwick[p];
            states[k]={pred.value+score,traceback ? int(path.size()) : -1};
            if (traceback) path.push_back({{i,j,score},pred.trace});
        }
        for (int k=0;k<4 && cell->id[k]>=0;++k) if (states[k].value>0) {
            if (states[k].value>best.value) best=states[k];
            for (int p=cell->id[k]-grid.begin+1;p<=n;p+=p&-p)
                if (states[k].value>fenwick[p].value) fenwick[p]=states[k];
        }
    }
    StructureHit hit{t,best.value*skip,{}};
    for (int k=best.trace;k>=0;k=path[k].prev) hit.trace.push_back(path[k].anchor);
    std::reverse(hit.trace.begin(),hit.trace.end());
    return hit;
}

inline Transform fragmentTransform(const vector<Frame>& a,const vector<Frame>& b,int i,int j,
                                   int alo,int ahi,int blo,int bhi,int radius) {
    vector<Landmark> points;
    for (int d=-radius;d<=radius;++d) if (i+d>=alo && i+d<ahi && j+d>=blo && j+d<bhi)
        points.push_back({i+d,j+d,1});
    vector<float> w(points.size(),1);
    return superpose(a,b,points,w);
}

inline vector<StructureHit> searchSegments(const vector<Frame>& a,const vector<Frame>& b,
                         const VoxelGrid& ga,const VoxelGrid& gb,const vector<float>& emit,const Sparse& prior) {
    int m=ga.end-ga.begin,n=gb.end-gb.begin;
    if (!m || !n) return {};
    int skip=max(1,m/64);
    vector<Transform> tries;
    auto anchors=landmarks(prior);
    anchors.erase(std::remove_if(anchors.begin(),anchors.end(),[&](auto p){
        return p.a<ga.begin || p.a>=ga.end || p.b<gb.begin || p.b>=gb.end;
    }),anchors.end());
    if (!anchors.empty()) {
        tries.push_back(robustTransform(a,b,anchors));
        for (int k=0;k<int(anchors.size());k+=max(1,int(anchors.size())/18)) {
            auto p=anchors[k];
            tries.push_back(fragmentTransform(a,b,p.a,p.b,ga.begin,ga.end,gb.begin,gb.end,3));
        }
    }
    // Independent short-fragment hypotheses cover the full dot plot, including
    // domains that received little probability in the sequence-only alignment.
    int bandA=max(5,(m+9)/10),bandB=max(5,(n+9)/10);
    int nb=(n+bandB-1)/bandB,ma=(m+bandA-1)/bandA;
    vector<float> best(ma*nb,impossible);
    vector<pair<int,int>> origins(best.size());
    // Rank seed centers by an ungapped segment log-likelihood. Accumulating a
    // rolling sum on each diagonal amortizes the complete seed scan.
    vector<float> support(emit.size());
    for (int diag=1-m;diag<n;++diag) {
        int x=max(0,-diag),y=x+diag,count=min(m-x,n-y);
        array<float,7> ring{};float sum=0;
        for (int t=0;t<count;++t) {
            int i=ga.begin+x+t,j=gb.begin+y+t;
            float v=std::clamp(std::log(emit[size_t(i)*b.size()+j]),-4.f,6.f);
            support[size_t(i)*b.size()+j]=std::clamp(1.f+.35f*v,.1f,2.5f);
            sum+=v-ring[t%7];ring[t%7]=v;
            if (t<6) continue;
            int ci=i-3,cj=j-3;
            int block=(ci-ga.begin)/bandA*nb+(cj-gb.begin)/bandB;
            if (sum>best[block]) {best[block]=sum;origins[block]={ci,cj};}
        }
    }
    for (size_t k=0;k<best.size();++k) if (best[k]>impossible/2) {
        auto [i,j]=origins[k];
        tries.push_back(fragmentTransform(a,b,i,j,ga.begin,ga.end,gb.begin,gb.end,3));
    }
    vector<StructureHit> hits;
    for (auto &t:tries) hits.push_back(spatialChain(a,b,ga.begin,ga.end,gb,t,skip,false,support));
    auto better=[](const StructureHit &x,const StructureHit &y){return x.score>y.score;};
    std::stable_sort(hits.begin(),hits.end(),better);
    vector<StructureHit> seeds;
    for (auto &h:hits) {
        bool novel=true;
        for (auto &prior:seeds) {
            double apart=0; int used=0;
            for (int i=ga.begin;i<ga.end;i+=max(1,m/8)) {
                apart+=(h.transform.map(a[i].pos)-prior.transform.map(a[i].pos)).norm2(); ++used;
            }
            if (apart/max(1,used)<25) {novel=false;break;}
        }
        if (novel) seeds.push_back(std::move(h));
        if (seeds.size()==14) break;
    }
    hits=std::move(seeds);
    for (auto &h:hits) {
        for (int k=0;k<4;++k) {
            int stride=(k<2) ? max(1,skip/2) : 1;
            auto trace=spatialChain(a,b,ga.begin,ga.end,gb,h.transform,stride,true,support);
            if (trace.trace.size()<3) {h=std::move(trace);break;}
            vector<float> w;
            for (auto p:trace.trace) w.push_back(p.weight*p.weight);
            h.transform=superpose(a,b,trace.trace,w);
            if (k==3) h=spatialChain(a,b,ga.begin,ga.end,gb,h.transform,1,true,support);
        }
    }
    std::stable_sort(hits.begin(),hits.end(),better);
    vector<StructureHit> unique;
    for (auto &hit:hits) {
        if (hit.trace.size()<3) continue;
        bool different=true;
        for (auto &other:unique) {
            float distance=0;
            for (auto p:hit.trace) distance+=(hit.transform.map(a[p.a].pos)-other.transform.map(a[p.a].pos)).norm2();
            if (distance/hit.trace.size()<9) different=false;
        }
        if (different) unique.push_back(std::move(hit));
        if (unique.size()==5) break;
    }
    return unique;
}

inline Sparse structureMixture(const vector<float>& em,const vector<Frame>& a,const vector<Frame>& b,
                               const vector<VoxelGrid>& ga,const vector<VoxelGrid>& gb,const Sparse& prior,
                               float gain,const Scoring& cfg) {
    if (ga.size()!=1 || gb.size()!=1) return prior;
    auto hits=searchSegments(a,b,ga[0],gb[0],em,prior);
    if (hits.empty()) return prior;
    int n=b.size(); float total=0,highest=-1e20;
    vector<float> mass;
    for (auto &h:hits) {
        float seq=0,pairs=0;
        for (auto p:h.trace) {
            seq+=p.weight*std::clamp(std::log(em[size_t(p.a)*n+p.b])*cfg.temperature,-2.f,3.f);
            pairs+=p.weight;
        }
        float value=h.score/min(a.size(),b.size())+.025f*seq/max(pairs,.001f);
        mass.push_back(value); highest=max(highest,value);
    }
    float diversity=.055f;
    for (float &w:mass) {w=std::exp((w-highest)/diversity);total+=w;}
    Sparse mixture;float sofar=0;
    float coverage=hits[0].score/min(a.size(),b.size()),confidence=std::clamp(2.7f*coverage,0.15f,1.f);
    float d0=4.5f;
    for (int k=0;k<int(hits.size());++k) if (mass[k]/total>=.025f) {
        vector<float> adjusted=em;
        auto &h=hits[k];
        for (int i=0;i<int(a.size());++i) {
            Frame f=rotateFrame(a[i],h.transform);
            for (int j=0;j<n;++j) {
                float score=match3d(f.pos,f,b[j],d0*d0);
                adjusted[size_t(i)*n+j]*=std::exp(gain*confidence*(score-.18f)/cfg.temperature);
            }
        }
        Sparse component=pairPosterior(adjusted,a.size(),b.size(),cfg);
        if (sofar==0) mixture=std::move(component);
        else mixture=mixSparse(mixture,component,mass[k]/(mass[k]+sofar),cfg.cut*.4f);
        sofar+=mass[k];
    }
    return mixture;
}
