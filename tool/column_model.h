#pragma once
#include "spatial_scores.h"

struct ColumnModel {
    const vector<Sequence>& seq;
    const vector<Signals>& sig;
    float influence=.35f;
    float embedding=1.8f;
};

struct ColumnSet {
    vector<int> index;
    vector<Column> aa;
    PackedEmbedding embed;
    ColumnSet(const Alignment& a,const vector<float>& weights,const vector<float>& occ,const ColumnModel& model) {
        int n=a.width(),d=model.sig[a.ids[0]].embed.width;
        vector<int> compressed(n,-1);
        for (int i=0;i<n;++i) if (occ[i]>=.30f) { compressed[i]=index.size();index.push_back(i); }
        int m=index.size();
        vector<Column> observed(m),prior(m);vector<float> mean(size_t(m)*d);
        vector<float> counts(m);
        for (int k=0;k<int(a.ids.size());++k) {
            int id=a.ids[k];auto &sig=model.sig[id];
            for (int i=0;i<n;++i) {
                int c=compressed[i],r=a.positions[k][i];if (r<0 || c<0) continue;
                float w=weights[k]/occ[i];
                int t=model.seq[id].aa[r];
                if (t<20) observed[c][t]+=w;
                else for (int z=0;z<20;++z) observed[c][z]+=w*bg[z];
                for (int z=0;z<20;++z) prior[c][z]+=w*sig.cs[r][z];
                if (d) {
                    const int8_t *x=sig.embed.bytes.data()+size_t(r)*d;
                    float gain=w*sig.embed.norm[r]; float *v=mean.data()+size_t(c)*d;
                    for (int z=0;z<d;++z) v[z]+=gain*x[z];
                }
                counts[c]+=1;
            }
        }
        aa.resize(m);
        for (int c=0;c<m;++c) {
            float tau=1.45f/(1.45f+std::sqrt(counts[c]));
            for (int t=0;t<20;++t) aa[c][t]=(1-tau)*observed[c][t]+tau*prior[c][t];
        }
        if (d) embed=packVectors(mean,m,d);
    }
};

inline void addColumnEvidence(vector<float>& score,const Alignment& a,const Alignment& b,
             const vector<float>& aw,const vector<float>& ao,const vector<float>& bw,const vector<float>& bo,
             const ColumnModel& model) {
    if (model.influence<=0 || a.ids.size()*b.ids.size()<2) return;
    ColumnSet x(a,aw,ao,model),y(b,bw,bo,model);
    int m=x.aa.size(),n=y.aa.size();
    if (!m || !n || size_t(m)*n>8000000) return;
    vector<float> emission(size_t(m)*n);
    Scoring cfg; cfg.temperature=.72f;
    cfg.gap=4.8f;cfg.extend=.35f;cfg.longGap=7.8f;cfg.longExt=.06f;
    for (int i=0;i<m;++i) {
        for (int t=0;t<20;++t) x.aa[i][t]/=bg[t];
        for (int j=0;j<n;++j) {
            float odds=0;
            for (int t=0;t<20;++t) odds+=x.aa[i][t]*y.aa[j][t];
            float s=1.48f*std::log(0.03f+0.97f*odds)+0.08f;
            emission[size_t(i)*n+j]=std::exp(s/cfg.temperature);
        }
    }
    if (x.embed.width) addCosines(emission,x.embed,y.embed,model.embedding,0.12,cfg.temperature);
    auto post=pairPosterior(emission,m,n,cfg);
    float strength=model.influence*(1.f-1.f/std::sqrt(float(a.ids.size()*b.ids.size())));
    int stride=b.width();
    for (int i=0;i<m;++i) {
        float *row=score.data()+size_t(x.index[i])*stride;
        for (int k=post.offsets[i];k<post.offsets[i+1];++k) {
            auto e=post.cells[k];int j=y.index[e.col];
            row[j]+=strength*ao[x.index[i]]*bo[j]*e.p;
        }
    }
}
