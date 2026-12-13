#pragma once
#include "consistency.h"

struct PairQuality {
    float identity=0,coverage=0,confidence=0;
};
inline PairQuality assess(const Sparse& p,const Sparse& reverse,const Sequence& a,const Sequence& b) {
    double mass=0,identical=0;
    for (int i=0;i<p.nr;++i) for (int k=p.offsets[i];k<p.offsets[i+1];++k) {
        auto e=p.cells[k];mass+=e.p;if (a.aa[i]==b.aa[e.col]) identical+=e.p;
    }
    return {float(identical/max(1.,mass)),float(mass/max(1,max(p.nr,p.nc))),.5f*(p.confidence()+reverse.confidence())};
}

inline vector<int> representativePositions(const Sparse& p) {
    auto anchors=bestAnchors(p);vector<int> map(p.nr,-1);
    for (auto [i,j]:anchors) map[i-1]=j-1;
    int before=-1,next=0;
    for (int i=0;i<p.nr;++i) {
        if (map[i]>=0) {before=i;continue;}
        next=max(next,i+1);while (next<p.nr && map[next]<0) ++next;
        int projected;
        if (before<0) projected=next<p.nr ? map[next]-(next-i) : i;
        else if (next==p.nr) projected=map[before]+(i-before);
        else projected=map[before]+(i-before)*(map[next]-map[before])/(next-before);
        map[i]=std::clamp(projected,0,p.nc-1);
    }
    return map;
}

inline Representation transfer(const Representation& src,const Sequence& query,const Sequence& center,
                               const vector<int>& map) {
    int n=query.aa.size();
    Representation r;r.dim=src.dim;r.hidden.resize(size_t(n)*r.dim);r.prediction.resize(n);
    if (!src.frames.empty()) {r.frames.resize(n);r.quality.resize(n);r.refined.resize(size_t(n)*384);}
    for (int i=0;i<n;++i) {
        int k=map[i];std::copy_n(src.hidden.data()+size_t(k)*r.dim,r.dim,r.hidden.data()+size_t(i)*r.dim);
        r.prediction[i]=src.prediction[k];int old=center.aa[k],current=query.aa[i];
        if (old!=current) {
            if (old<20) r.prediction[i][old]-=2.75f;
            if (current<20) r.prediction[i][current]+=2.75f;
        }
        if (!src.frames.empty()) {
            r.frames[i]=src.frames[k];r.quality[i]=src.quality[k];
            std::copy_n(src.refined.data()+size_t(k)*384,384,r.refined.data()+size_t(i)*384);
        }
    }
    return r;
}

inline vector<Representation> encodeClusters(const ProteinEncoder& encoder,const vector<Sequence>& s,
                           const vector<vector<PairQuality>>& score,const Library& basic) {
    int n=s.size();vector<int> parent(n,-1),centers;
    for (int i=0;i<n;++i) {
        int best=-1;float high=0;
        for (int c=0;c<int(centers.size());++c) {
            auto q=score[i][centers[c]];
            if (q.identity>.89f && q.coverage>.96f && q.confidence>.91f && q.identity>high) {best=c;high=q.identity;}
        }
        if (best<0) {best=centers.size();centers.push_back(i);}
        parent[i]=best;
    }
    if (int(centers.size())==n) return encoder.encode(s);
    vector<Sequence> selected;for (int id:centers) selected.push_back(s[id]);
    auto encoded=encoder.encode(selected);vector<Representation> out(n);
    for (int id=0;id<n;++id) if (id!=centers[parent[id]]) {
        int c=centers[parent[id]];
        out[id]=transfer(encoded[parent[id]],s[id],s[c],representativePositions(basic[id][c]));
    }
    for (int c=0;c<int(centers.size());++c) out[centers[c]]=std::move(encoded[c]);
    return out;
}
