#pragma once
#include "base.h"

constexpr array<float,20> bg = {0.0742f,0.0516f,0.0446f,0.0536f,0.0247f,
    0.0343f,0.0543f,0.0741f,0.0262f,0.0679f,0.0989f,0.0582f,0.0250f,
    0.0474f,0.0385f,0.0572f,0.0509f,0.0130f,0.0323f,0.0729f};

inline int resourceLimit(const char* name,int fallback) {
    const char* text=std::getenv(name);
    if (!text) return fallback;
    char* end=nullptr;
    long limit=std::strtol(text,&end,10);
    return *text && !*end && limit>0 && limit<=std::numeric_limits<int>::max() ? int(limit) : fallback;
}

template<class T> inline vector<T> readData(std::istream &in,size_t count) {
    vector<T> v(count);
    in.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(T));
    if (!in) throw std::runtime_error("truncated model data");
    return v;
}

struct ContextLibrary {
    int states,window;
    vector<float> bias,weights,output;

    explicit ContextLibrary(const string &file) {
        std::ifstream in(file,std::ios::binary);
        auto dims=readData<int32_t>(in,2);
        states=dims[0]; window=dims[1];
        if (states!=4000 || window!=13) throw std::runtime_error("invalid context model dimensions");
        bias=readData<float>(in,states);
        auto packed=readData<int16_t>(in,window*types*states);
        weights.assign(packed.begin(),packed.end());
        for (auto &v:weights) v*=0.001f;
        output=readData<float>(in,20*states);
    }

    vector<Column> predict(const Sequence &s) const {
        int len=s.aa.size();
        vector<Column> profile(len);
        vector<float> scores(states);
        for (int i=0;i<len;++i) {
            scores=bias;
            for (int k=0;k<window;++k) {
                int j=i+k-window/2;
                if (j<0 || j>=len) continue;
                const float *w=weights.data()+(k*types+s.aa[j])*states;
                for (int t=0;t<states;++t) scores[t]+=w[t];
            }
            float peak=*std::max_element(scores.begin(),scores.end());
            // Only a few states dominate each softmax; truncate its tiny tail.
            float total=0;
            for (int t=0;t<states;++t) if (scores[t]>peak-12.f) {
                float p=std::exp(scores[t]-peak);
                total+=p;
                for (int a=0;a<20;++a) profile[i][a]+=p*output[a*states+t];
            }
            for (int a=0;a<20;++a) profile[i][a]/=total;
        }
        return profile;
    }
};
