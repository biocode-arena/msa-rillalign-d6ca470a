#pragma once
#include "pairs.h"

inline void mixPrediction(Signals &sig,const Representation &rep,const Sequence &s,float mix) {
    if (rep.prediction.empty() || mix<=0) return;
    float observed=2.75f,soft=1.15f;
    for (int i=0;i<int(s.aa.size());++i) {
        Column scores=rep.prediction[i];
        if (s.aa[i]<20) scores[s.aa[i]]-=observed;
        float best=*std::max_element(scores.begin(),scores.begin()+20),sum=0;
        for (int a=0;a<20;++a) { scores[a]=std::exp((scores[a]-best)/soft); sum+=scores[a]; }
        for (int a=0;a<20;++a) {
            sig.cs[i][a]=(1-mix)*sig.cs[i][a]+mix*scores[a]/sum;
            sig.logodds[i][a]=std::log(max(0.0001f,sig.cs[i][a])/bg[a]);
        }
    }
}
