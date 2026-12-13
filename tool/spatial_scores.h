#pragma once
#include "pairs.h"

inline PackedEmbedding packVectors(const vector<float>& values,int rows,int dim) {
    int w=(dim+63)/64*64;
    PackedEmbedding out{w,vector<int8_t>(size_t(rows)*w),vector<float>(rows),vector<int>(rows)};
    for (int i=0;i<rows;++i) {
        auto *dst=out.bytes.data()+size_t(i)*w;
        const float *src=values.data()+size_t(i)*dim;
        float peak=0.0001f;
        for (int t=0;t<dim;++t) peak=max(peak,std::abs(src[t]));
        int sum=0,norm=0;
        for (int t=0;t<dim;++t) {
            int q=int(std::nearbyint(src[t]*(63.f/peak)));
            dst[t]=q; sum+=q; norm+=q*q;
        }
        out.norm[i]=1.f/std::sqrt(float(max(norm,1)));
        out.compensation[i]=64*sum;
    }
    return out;
}

inline void addCosines(vector<float>& em,const PackedEmbedding& a,const PackedEmbedding& b,
                       float weight,float offset,float temp) {
    if (weight==0 || a.width==0) return;
    for (int i=0;i<int(a.norm.size());++i) for (int j=0;j<int(b.norm.size());++j) {
        int dot=embeddingDot(a.bytes.data()+size_t(i)*a.width,b.bytes.data()+size_t(j)*b.width,
                             a.width,b.compensation[j]);
        float sim=dot*a.norm[i]*b.norm[j];
        em[size_t(i)*b.norm.size()+j]*=std::exp(weight*(sim-offset)/temp);
    }
}

struct Landmark { int a,b; float weight; };
inline vector<Landmark> landmarks(const Sparse &post) {
    vector<Landmark> out;
    int block=max(3,(post.nr+95)/96);
    for (int begin=0;begin<post.nr;begin+=block) {
        Landmark best{0,0,0};
        for (int i=begin;i<min(post.nr,begin+block);++i) {
            for (int k=post.offsets[i];k<post.offsets[i+1];++k) {
                auto e=post.cells[k]; if (e.p>best.weight) best={i,e.col,e.p};
            }
        }
        if (best.weight>0.13f) out.push_back(best);
    }
    return out;
}

