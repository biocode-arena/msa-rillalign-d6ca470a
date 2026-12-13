#pragma once
#include "encoder.h"

struct PackedEmbedding {
    int width=0;
    vector<int8_t> bytes;
    vector<float> norm;
    vector<int> compensation;
};

inline vector<PackedEmbedding> packEmbeddings(const vector<Sequence> &s,vector<Representation> &rep) {
    int n=s.size(),d=rep[0].dim;
    int width=(d+63)/64*64;
    vector<vector<double>> means(n,vector<double>(d)),aaMean(types,vector<double>(d));
    vector<double> all(d),variance(d),used(types);
    int total=0;
    for (int id=0;id<n;++id) {
        int len=s[id].aa.size();
        for (int i=0;i<len;++i) {
            int a=s[id].aa[i]; float *x=rep[id].hidden.data()+size_t(i)*d;
            float sum=0,sq=0;
            #pragma omp simd reduction(+:sum,sq)
            for (int t=0;t<d;++t) { sum+=x[t]; sq+=x[t]*x[t]; }
            float mean=sum/d;
            float factor=1.f/std::sqrt(max(1e-6f,sq/d-mean*mean));
            for (int t=0;t<d;++t) {
                x[t]=(x[t]-mean)*factor;
                means[id][t]+=x[t]; aaMean[a][t]+=x[t]; all[t]+=x[t];
            }
            ++used[a];
        }
        for (auto &v:means[id]) v/=max(1,len);
        total+=len;
    }
    for (auto &v:all) v/=max(1,total);
    for (int a=0;a<types;++a) for (int t=0;t<d;++t)
        aaMean[a][t]=(aaMean[a][t]-used[a]*all[t])/(used[a]+3);
    float amino=0.65f,chain=0.55f;
    vector<float> var(d);
    for (int id=0;id<n;++id) {
        for (int i=0;i<int(s[id].aa.size());++i) {
            float *x=rep[id].hidden.data()+size_t(i)*d;
            for (int t=0;t<d;++t) {
                x[t]-=all[t]+amino*aaMean[s[id].aa[i]][t]+chain*(means[id][t]-all[t]);
                variance[t]+=x[t]*x[t];
            }
        }
    }
    float whitening=0.8f;
    for (int t=0;t<d;++t)
        var[t]=std::pow(max(1e-9,variance[t]/max(1,total)),-0.5*whitening);
    vector<PackedEmbedding> result(n);
    #pragma omp parallel for schedule(dynamic)
    for (int id=0;id<n;++id) {
        int len=s[id].aa.size();
        auto &out=result[id]; out.width=width; out.bytes.resize(size_t(len)*width);
        out.norm.resize(len); out.compensation.resize(len);
        vector<float> row(d);
        for (int i=0;i<len;++i) {
            const float *x=rep[id].hidden.data()+size_t(i)*d;
            float peak=1e-5f;
            for (int t=0;t<d;++t) {
                row[t]=min(5.f,max(-5.f,x[t]*var[t])); peak=max(peak,std::abs(row[t]));
            }
            auto *dst=out.bytes.data()+size_t(i)*width;
            int sum=0,sq=0;
            for (int t=0;t<d;++t) {
                int q=int(std::nearbyint(row[t]*(63.f/peak)));
                dst[t]=int8_t(q); sum+=q; sq+=q*q;
            }
            out.norm[i]=1.f/std::sqrt(float(max(1,sq))); out.compensation[i]=sum*64;
        }
    }
    return result;
}

inline int embeddingDot(const int8_t* a,const int8_t* b,int width,int correction) {
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
    __m512i acc=_mm512_setzero_si512(),offset=_mm512_set1_epi8(64);
    for (int k=0;k<width;k+=64) {
        __m512i v=_mm512_add_epi8(_mm512_loadu_si512(a+k),offset);
        acc=_mm512_dpbusd_epi32(acc,v,_mm512_loadu_si512(b+k));
    }
    return _mm512_reduce_add_epi32(acc)-correction;
#elif defined(__AVX2__)
    __m256i acc=_mm256_setzero_si256(),offset=_mm256_set1_epi8(64);
    for (int k=0;k<width;k+=32) {
        auto a0=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a+k));
        auto b0=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b+k));
#if defined(__AVXVNNI__)
        acc=_mm256_dpbusd_avx_epi32(acc,_mm256_add_epi8(a0,offset),b0);
#else
        auto d=_mm256_maddubs_epi16(_mm256_add_epi8(a0,offset),b0);
        acc=_mm256_add_epi32(acc,_mm256_madd_epi16(d,_mm256_set1_epi16(1)));
#endif
    }
    alignas(32) int lanes[8]; _mm256_store_si256(reinterpret_cast<__m256i*>(lanes),acc);
    return std::accumulate(lanes,lanes+8,-correction);
#else
    int val=0;
    for (int k=0;k<width;++k) val+=a[k]*b[k];
    return val;
#endif
}
