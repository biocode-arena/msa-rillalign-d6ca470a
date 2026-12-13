#pragma once
#include "frames.h"

// The geometric readout uses the learned weighted mixture of language-model
// layers and, for the frame calculation, all directed attention channels.
struct GeometryProbe {
    int dim,layers,channels,width;
    vector<float> mix,aa;
    LayerNorm seqNorm,frameNorm;
    DenseLayer seqFirst,seqSecond,pairFirst;
    array<float,256> lookup{};
    explicit GeometryProbe(const string& path) {
        std::ifstream f(path,std::ios::binary);
        auto d=readData<int32_t>(f,3);
        dim=d[0];layers=d[1];channels=d[2];width=(channels+15)/16*16;
        if (dim<64 || dim>4096 || channels<16 || channels>2048) throw std::runtime_error("invalid geometry model");
        mix=readData<float>(f,layers+1);seqNorm=LayerNorm(f,dim);
        seqFirst=DenseLayer(f,dim,1024);seqSecond=DenseLayer(f,1024,384);
        aa=readData<float>(f,21*384);frameNorm=LayerNorm(f,384);pairFirst=DenseLayer(f,width,128);
        for (unsigned k=1;k<256;++k) {
            uint32_t bits=(k+(96u<<3))<<20;
            std::memcpy(&lookup[k],&bits,4);
        }
    }
    static uint8_t compress(float p) {
        uint32_t bits;std::memcpy(&bits,&p,4);
        return uint8_t(std::clamp(int((bits+(1u<<19))>>20)-(96<<3),0,255));
    }
    vector<float> sequenceFeatures(const vector<float>& mixture,const vector<int>& residues) const {
        int rows=residues.size();vector<float> x,y,z;
        seqNorm.apply(mixture,rows,x);seqFirst.apply(x,rows,y);
        #pragma omp parallel for simd schedule(static)
        for (size_t i=0;i<y.size();++i) y[i]=max(0.f,y[i]);
        seqSecond.apply(y,rows,z);
        #pragma omp parallel for schedule(static)
        for (int i=0;i<rows;++i) {
            const auto *v=aa.data()+384*residues[i];auto *r=z.data()+size_t(i)*384;
            for (int t=0;t<384;++t) r[t]+=v[t];
        }
        frameNorm.apply(z,rows,x);return x;
    }
    PairGeometry pairFeatures(const vector<uint8_t>& attention,int length,const FramePredictor& model) const {
        PairGeometry pg(length);
        int cells=length*length;
        constexpr int block=4096;
        vector<float> x,h;
        for (int first=0;first<cells;first+=block) {
            int count=min(block,cells-first),rows=(count+7)/8*8;
            x.resize(size_t(rows)*width);
            #pragma omp parallel for schedule(static)
            for (int start=0;start<rows;start+=16) {
                int stop=min(count,start+16);
                int cell=first+start;
                const uint8_t *v=attention.data()+size_t(cell/64)*channels*64+cell%64;
                for (int k=0;k<channels;++k,v+=64)
                    for (int r=start;r<stop;++r) x[size_t(r)*width+k]=lookup[v[r-start]];
                for (int r=start;r<stop;++r) {
                    float *row=x.data()+size_t(r)*width;
                    float sum=0,sq=0;
                    #pragma omp simd reduction(+:sum,sq)
                    for (int t=0;t<channels;++t) {sum+=row[t];sq+=row[t]*row[t];}
                    float mean=sum/channels,scale=1.f/std::sqrt(max(0.f,sq/channels-mean*mean)+1e-5f);
                    for (int t=0;t<channels;++t) row[t]=(row[t]-mean)*scale;
                    std::fill(row+channels,row+width,0.f);
                }
            }
            pairFirst.apply(x,rows,h);
            #pragma omp parallel for simd schedule(static)
            for (size_t i=0;i<h.size();++i) h[i]=max(0.f,h[i]);
            model.projectPairs(h,rows,count,first,pg);
        }
        return pg;
    }
};
