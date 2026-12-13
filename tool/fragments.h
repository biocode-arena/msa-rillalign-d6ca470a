#pragma once
#include "pairs.h"

// Local supporting paths for a residue pair. Discounting distant matches
// keeps separate copies of a domain in contention until family consistency.
inline Sparse fragmentLibrary(const vector<float>& emit,int m,int n,const Scoring& cfg) {
    float memory=.84f,temperature=1.45f;
    vector<float> sums(size_t(m)*n),sub(sums.size());
    for (size_t k=0;k<sub.size();++k) sub[k]=std::clamp(std::log(emit[k])*cfg.temperature,-8.f,12.f);
    vector<float> h(n),g(n);
    float go=3.3f,ge=.55f;
    for (int reverse=0;reverse<=1;++reverse) {
        std::fill(h.begin(),h.end(),0.f);std::fill(g.begin(),g.end(),impossible);
        for (int i=0;i<m;++i) {
            int a=reverse ? m-1-i : i;
            float diag=0,left=0,f=impossible;
            for (int j=0;j<n;++j) {
                int b=reverse ? n-1-j : j;
                size_t k=size_t(a)*n+b;
                float context=memory*max(0.f,diag);
                float match=sub[k]+context,up=h[j];
                f=max(memory*left-go,memory*f-ge);
                g[j]=max(memory*up-go,memory*g[j]-ge);
                diag=up;left=h[j]=max(match,max(g[j],f));
                sums[k]+=context;
            }
        }
    }
    vector<float> rows(m),cols(n);
    for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
        size_t k=size_t(i)*n+j;
        float value=std::exp(std::clamp((sums[k]+1.2f*sub[k])/temperature,-50.f,62.f));
        sums[k]=value;rows[i]+=value;cols[j]+=value;
    }
    float null=std::exp(5.f/temperature);
    for (float& x:rows) x=1.f/std::sqrt(x+null);
    for (float& x:cols) x=1.f/std::sqrt(x+null);
    Sparse s{m,n,vector<int>(m+1),{}};
    for (int i=0;i<m;++i) {
        for (int j=0;j<n;++j) {
            float prob=sums[size_t(i)*n+j]*rows[i]*cols[j];
            if (prob>=.008f) s.cells.push_back({j,prob});
        }
        s.offsets[i+1]=s.cells.size();
    }
    return s;
}
