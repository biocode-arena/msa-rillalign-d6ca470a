#pragma once
#include "mapped.h"
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif

// A dense layer stores blocks of 16 output channels. Four coefficients for
// one channel are adjacent, so an unsigned/signed byte dot uses one int32 lane.
struct DenseLayer {
    int input=0,output=0;
    vector<float> scale,bias;
    vector<int32_t> correction;
    vector<int8_t> coeff;
    const int8_t *mapped=nullptr;
    DenseLayer()=default;
    DenseLayer(std::istream &in,int k,int n):input(k),output(n) {
        scale=readData<float>(in,n); bias=readData<float>(in,n);
        correction=readData<int32_t>(in,n);
        if (auto *file=dynamic_cast<ModelStream*>(&in)) mapped=file->take(size_t(k)*n);
        else coeff=readData<int8_t>(in,size_t(k)*n);
    }
    static int broadcast(const uint8_t* p) {
        int value;
        std::memcpy(&value,p,sizeof(value));
        return value;
    }
    static constexpr int tile=8;
    void kernel(const uint8_t *a,const float *rowScale,int block,float *out,bool add) const {
        const int j=16*block;
        const int8_t *w=(mapped ? mapped : coeff.data())+size_t(j)*input;
#if defined(__AVX512VNNI__) && defined(__AVX512F__)
        __m512i dot[tile];
        for (auto &acc:dot) acc=_mm512_loadu_si512(correction.data()+j);
        for (int k=0;k<input;k+=4,w+=64) {
            __m512i cw=_mm512_loadu_si512(w);
            for (int b=0;b<tile;++b)
                dot[b]=_mm512_dpbusd_epi32(dot[b],_mm512_set1_epi32(broadcast(a+b*input+k)),cw);
        }
        __m512 gain=_mm512_loadu_ps(scale.data()+j),offset=_mm512_loadu_ps(bias.data()+j);
        for (int b=0;b<tile;++b) {
            float *dst=out+b*output+j;
            __m512 result=_mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(dot[b]),gain),
                                         _mm512_set1_ps(rowScale[b]),offset);
            if (add) result=_mm512_add_ps(result,_mm512_loadu_ps(dst));
            _mm512_storeu_ps(dst,result);
        }
#elif defined(__AVX2__)
        for (int half=0;half<16;half+=8) {
            __m256i dot[tile];
            for (auto &acc:dot)
                acc=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(correction.data()+j+half));
            const int8_t *ptr=w+half*4;
            for (int k=0;k<input;k+=4,ptr+=64) {
                __m256i cw=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
                for (int b=0;b<tile;++b) {
                    __m256i av=_mm256_set1_epi32(broadcast(a+b*input+k));
#if defined(__AVXVNNI__)
                    dot[b]=_mm256_dpbusd_avx_epi32(dot[b],av,cw);
#else
                    __m256i shortDot=_mm256_maddubs_epi16(av,cw);
                    dot[b]=_mm256_add_epi32(dot[b],_mm256_madd_epi16(shortDot,_mm256_set1_epi16(1)));
#endif
                }
            }
            for (int b=0;b<tile;++b) {
                float *dst=out+b*output+j+half;
                __m256 d=_mm256_mul_ps(_mm256_cvtepi32_ps(dot[b]),_mm256_loadu_ps(scale.data()+j+half));
                __m256 result=_mm256_add_ps(_mm256_mul_ps(d,_mm256_set1_ps(rowScale[b])),
                                           _mm256_loadu_ps(bias.data()+j+half));
                if (add) result=_mm256_add_ps(result,_mm256_loadu_ps(dst));
                _mm256_storeu_ps(dst,result);
            }
        }
#else
        for (int b=0;b<tile;++b) for (int c=0;c<16;++c) {
            int sum=correction[j+c];
            for (int k=0;k<input;++k) sum+=a[b*input+k]*w[(k/4)*64+c*4+(k%4)];
            float val=sum*scale[j+c]*rowScale[b]+bias[j+c];
            if (add) out[b*output+j+c]+=val;
            else out[b*output+j+c]=val;
        }
#endif
    }
    void apply(const vector<float>& x,int rows,vector<float>& out,bool add=false) const {
        // rows includes padding to a multiple of tile.
        vector<uint8_t> act(size_t(rows)*input);
        vector<float> gains(rows);
        #pragma omp parallel for schedule(static)
        for (int i=0;i<rows;++i) {
            const float *r=x.data()+size_t(i)*input;
            float peak=0.00001f;
            #pragma omp simd reduction(max:peak)
            for (int k=0;k<input;++k) peak=max(peak,std::abs(r[k]));
            float q=63.f/peak;
            gains[i]=peak/63.f;
            auto *dst=act.data()+size_t(i)*input;
            #pragma omp simd
            for (int k=0;k<input;++k) dst[k]=uint8_t(64+int(std::nearbyint(r[k]*q)));
        }
        out.resize(size_t(rows)*output);
        int chunks=(rows+127)/128;
        #pragma omp parallel for collapse(2) schedule(static)
        for (int b=0;b<output/16;++b) for (int c=0;c<chunks;++c) {
            int stop=min(rows,128*(c+1));
            for (int r=c*128;r<stop;r+=tile)
                kernel(act.data()+size_t(r)*input,gains.data()+r,b,out.data()+size_t(r)*output,add);
        }
    }
};

struct LayerNorm {
    vector<float> gain,bias;
    LayerNorm()=default;
    LayerNorm(std::istream &in,int d):gain(readData<float>(in,d)),bias(readData<float>(in,d)) {}
    void apply(const vector<float>& x,int rows,vector<float>& out) const {
        const int d=gain.size();
        out.resize(size_t(rows)*d);
        #pragma omp parallel for schedule(static)
        for (int i=0;i<rows;++i) {
            const float *r=x.data()+size_t(i)*d;
            float sum=0,sq=0;
            #pragma omp simd reduction(+:sum,sq)
            for (int k=0;k<d;++k) { sum+=r[k]; sq+=r[k]*r[k]; }
            float mean=sum/d;
            float inv=1.f/std::sqrt(max(0.f,sq/d-mean*mean)+1e-5f);
            float *y=out.data()+size_t(i)*d;
            #pragma omp simd
            for (int k=0;k<d;++k) y[k]=(r[k]-mean)*inv*gain[k]+bias[k];
        }
    }
};

inline float fastExp(float x) {
    // Range reduction and a degree-four Taylor polynomial on [0, ln(2)].
    if (x<=-80.f) return 0;
    int k=int(std::floor(x*1.44269504089f));
    float r=x-k*0.69314718056f;
    uint32_t bits=uint32_t(k+127)<<23;
    float factor; std::memcpy(&factor,&bits,4);
    return factor*(1+r*(1+r*(0.5f+r*(0.16666667f+r*0.04166667f))));
}

inline void gelu(vector<float>& x) {
    // Normal-CDF approximation, maximum absolute CDF error below 8e-8
    // before evaluating the exponential in single precision.
    #pragma omp parallel for simd schedule(static)
    for (size_t i=0;i<x.size();++i) {
        float z=x[i],a=std::abs(z),t=1.f/(1.f+0.2316419f*a);
        float tail=t*(0.319381530f+t*(-0.356563782f+t*(1.781477937f+
                   t*(-1.821255978f+t*1.330274429f))))*0.39894228f*fastExp(-0.5f*a*a);
        x[i]=z*(z>=0 ? 1-tail : tail);
    }
}

