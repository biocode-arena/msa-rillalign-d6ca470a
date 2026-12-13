#pragma once
#include "column_model.h"
#include "long_pairs.h"

using Library=vector<vector<Sparse>>;

inline vector<pair<int,int>> pairList(int n) {
    vector<pair<int,int>> list;
    for (int i=0;i<n;++i) for (int j=i+1;j<n;++j) list.emplace_back(i,j);
    return list;
}

inline vector<double> sequenceWeights(const vector<vector<float>> &sim) {
    int n=sim.size();
    vector<double> weights(n,1);
    for (int i=0;i<n;++i) {
        double density=1;
        for (int j=0;j<n;++j) if (i!=j)
            density+=std::pow(max(0.f,(sim[i][j]-0.35f)/0.65f),3);
        weights[i]=1/std::sqrt(density);
    }
    return weights;
}

// Sparse posterior transport through a bounded set of intermediate sequences.
// Include newly supported cells so an indirect match can fix a weak direct pair.
inline Library consistency(const Library &old,const vector<vector<float>> &sim,
                           const vector<double> &weight,float direct,float cutoff,int limit) {
    int n=old.size();
    Library out(n,vector<Sparse>(n));
    auto pairs=pairList(n);
    #pragma omp parallel for schedule(dynamic)
    for (int p=0;p<int(pairs.size());++p) {
        auto [a,b]=pairs[p];
        const Sparse &ab=old[a][b];
        vector<pair<float,int>> bridges;
        for (int c=0;c<n;++c) if (c!=a && c!=b)
            bridges.push_back({float(weight[c])*(0.12f+min(sim[a][c],sim[b][c])),c});
        if (int(bridges.size())>limit) {
            std::partial_sort(bridges.begin(),bridges.begin()+limit,bridges.end(),std::greater<>());
            bridges.resize(limit);
        }
        float via=0;
        for (auto bc:bridges) via+=bc.first;
        float own=direct*via/max(0.01f,1.f-direct)+0.8f;
        float inv=1.f/(own+via);
        Sparse result{ab.nr,ab.nc,vector<int>(ab.nr+1),{}};
        vector<float> buffer(ab.nc);
        vector<int> used;
        for (int i=0;i<ab.nr;++i) {
            used.clear();
            auto add=[&](int j,float mass) {
                if (!buffer[j]) used.push_back(j);
                buffer[j]+=mass;
            };
            for (int t=ab.offsets[i];t<ab.offsets[i+1];++t) {
                auto e=ab.cells[t]; add(e.col,own*e.p);
            }
            for (auto [w,c]:bridges) {
                auto &ac=old[a][c]; auto &cb=old[c][b];
                for (int x=ac.offsets[i];x<ac.offsets[i+1];++x) {
                    auto link=ac.cells[x];
                    float k=w*link.p;
                    for (int y=cb.offsets[link.col];y<cb.offsets[link.col+1];++y) {
                        auto e=cb.cells[y]; add(e.col,k*e.p);
                    }
                }
            }
            std::sort(used.begin(),used.end());
            for (int j:used) {
                float mass=buffer[j]*inv;
                if (mass>=cutoff) result.cells.push_back({j,mass});
                buffer[j]=0;
            }
            result.offsets[i+1]=result.cells.size();
        }
        if (n>28) {
            result.limitRows(16);auto reverse=result.transpose();reverse.limitRows(16);result=reverse.transpose();
            out[b][a]=std::move(reverse);
        } else out[b][a]=result.transpose();
        out[a][b]=std::move(result);
    }
    return out;
}

struct Coordinates {
    vector<vector<int>> rawToCol;
    vector<float> occ,weight;
    Coordinates(const Alignment &a,const vector<double> &seqWeight)
        :rawToCol(a.ids.size()),occ(a.width()),weight(a.ids.size()) {
        double sum=0;
        for (int id:a.ids) sum+=seqWeight[id];
        for (size_t k=0;k<a.ids.size();++k) {
            weight[k]=seqWeight[a.ids[k]]/sum;
            auto &pos=rawToCol[k];
            for (int i=0;i<a.width();++i) if (a.positions[k][i]>=0) {
                pos.push_back(i); occ[i]+=weight[k];
            }
        }
    }
};

struct Decode {
    float open=0.22f;
    float ext=0.025f;
    float weak=0.012f;
};

inline Alignment posteriorMerge(const Alignment &a,const Alignment &b,const Library &lib,
                     const vector<double> &weights,const Decode &decode,const ColumnModel* model=nullptr) {
    int m=a.width(),n=b.width();
    Coordinates pa(a,weights),pb(b,weights);
    if (size_t(m)*n>size_t(resourceLimit("RILL_PROFILE_CELLS",6500000))) {
        int bestX=0,bestY=0;float highest=-1;
        for (int x=0;x<int(a.ids.size());++x) for (int y=0;y<int(b.ids.size());++y) {
            const auto &p=lib[a.ids[x]][b.ids[y]];
            float coverage=p.confidence()*std::sqrt(float(min(p.nr,p.nc)));
            if (coverage>highest) {highest=coverage;bestX=x;bestY=y;}
        }
        auto pivots=bestAnchors(lib[a.ids[bestX]][b.ids[bestY]],&pa.rawToCol[bestX],&pb.rawToCol[bestY]);
        Band band(m,n,pivots,max(40,min(192,3000000/max(1,m))));
        vector<float> cells(band.offset.back());
        for (size_t x=0;x<a.ids.size();++x) for (size_t y=0;y<b.ids.size();++y) {
            const auto &p=lib[a.ids[x]][b.ids[y]];
            float w=pa.weight[x]*pb.weight[y];
            for (int k=0;k<p.nr;++k) {
                int i=1+pa.rawToCol[x][k];
                for (int t=p.offsets[k];t<p.offsets[k+1];++t) {
                    auto e=p.cells[t];int j=1+pb.rawToCol[y][e.col];
                    if (band.contains(i,j)) cells[band.index(i,j)]+=w*e.p;
                }
            }
        }
        auto path=bandPath(band,pa.occ,pb.occ,decode.open,decode.ext,.1f,[&](int i,int j){
            return cells[band.index(i+1,j+1)]-decode.weak*pa.occ[i]*pb.occ[j];
        });
        return combine(a,b,path);
    }
    vector<float> score(size_t(m)*n);
    for (int i=0;i<m;++i) for (int j=0;j<n;++j)
        score[size_t(i)*n+j]=-decode.weak*pa.occ[i]*pb.occ[j];
    for (size_t x=0;x<a.ids.size();++x) for (size_t y=0;y<b.ids.size();++y) {
        const Sparse &l=lib[a.ids[x]][b.ids[y]];
        const vector<int> &jpos=pb.rawToCol[y];
        float w=pa.weight[x]*pb.weight[y];
        for (int k=0;k<l.nr;++k) {
            float *row=score.data()+size_t(pa.rawToCol[x][k])*n;
            for (int t=l.offsets[k];t<l.offsets[k+1];++t) {
                auto e=l.cells[t];
                row[jpos[e.col]]+=w*e.p;
            }
        }
    }
    if (model) addColumnEvidence(score,a,b,pa.weight,pa.occ,pb.weight,pb.occ,*model);
    auto p=affinePath(score,m,n,pa.occ,pb.occ,decode.open,decode.ext,0.1);
    return combine(a,b,p);
}

inline Alignment selectRows(const Alignment &a,const vector<bool> &group,bool inside) {
    int w=a.width();
    vector<uint8_t> keep(w);
    for (size_t k=0;k<a.ids.size();++k) if (group[a.ids[k]]==inside)
        for (int i=0;i<w;++i) if (a.positions[k][i]>=0) keep[i]=1;
    Alignment out;
    for (size_t k=0;k<a.ids.size();++k) if (group[a.ids[k]]==inside) {
        out.ids.push_back(a.ids[k]);
        out.positions.emplace_back();
        auto &v=out.positions.back();
        v.reserve(w);
        for (int i=0;i<w;++i) if (keep[i]) v.push_back(a.positions[k][i]);
    }
    return out;
}

inline Alignment assemble(const vector<Sequence> &s,const Guide &g,const Library &lib,
                          const vector<double> &weights,const Decode &decode,const ColumnModel* model=nullptr) {
    int n=g.n;
    vector<Alignment> nodes(2*n-1);
    vector<vector<int>> members(2*n-1);
    for (int i=0;i<n;++i) {
        nodes[i]=leaf(i,s[i].aa.size()); members[i]={i};
    }
    int k=n;
    for (auto [a,b]:g.children) {
        nodes[k]=posteriorMerge(nodes[a],nodes[b],lib,weights,decode,model);
        members[k]=nodes[k].ids;
        nodes[a]={}; nodes[b]={};
        ++k;
    }
    Alignment cur=std::move(nodes.back());
    size_t visitBudget=n>32 ? 50000000 : 36000000;
    size_t spent=0;
    for (int h=2*n-3;h>=0 && spent<=visitBudget;--h) {
        if (h==g.children.back().first || h==g.children.back().second) continue;
        vector<bool> group(n,false);
        for (int id:members[h]) group[id]=true;
        auto a=selectRows(cur,group,true),b=selectRows(cur,group,false);
        spent+=size_t(a.width())*b.width();
        cur=posteriorMerge(a,b,lib,weights,decode,model);
    }
    return cur;
}
