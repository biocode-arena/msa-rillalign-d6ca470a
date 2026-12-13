#pragma once
#include "geometry_probe.h"

struct EncoderLayer {
    LayerNorm attnNorm;
    DenseLayer qkv,project;
    LayerNorm mlpNorm;
    DenseLayer expand,contract;
    EncoderLayer(std::istream &in,int d):attnNorm(in,d),qkv(in,d,3*d),project(in,d,d),
        mlpNorm(in,d),expand(in,d,4*d),contract(in,4*d,d) {}
};

struct Representation {
    int dim=384;
    vector<float> hidden,refined,quality;
    vector<Frame> frames;
    vector<Column> prediction;
};
struct Segment {
    int id,lo,hi,keepLo,keepHi,start=0;
    int length() const {return hi-lo+2;}
};

class ProteinEncoder {
    ModelStream in;
    const GeometryProbe& probe;
    const FramePredictor* frameModel;
    int dim,layers,heads;
    vector<float> token,sine,cosine,headBias;
    LayerNorm finalNorm,headNorm;
    vector<EncoderLayer> layer;
    DenseLayer head;
    static constexpr int maxWindow=992,margin=80;
    static int tokenFor(char a) {
        static const string table="LAGVSERTIDPKQNFYMHWCXBUZO";
        auto i=table.find(a);return i==string::npos ? 3 : int(i)+4;
    }
    void attend(const Segment& s,int h,const vector<float>& qkv,vector<float>& mixed,
                vector<uint8_t>& recorded,int channel) const {
        constexpr int width=64,half=32;
        int len=s.length(),n=len-2;
        vector<float> data(size_t(3)*len*width),scores(len);
        float *q=data.data(),*k=q+len*width,*v=k+len*width;
        for (int i=0;i<len;++i) {
            const auto *src=qkv.data()+size_t(s.start+i)*dim*3+h*width;
            for (int j=0;j<half;++j) {
                float cs=cosine[i*half+j],sn=sine[i*half+j];
                float x=src[j],y=src[j+half];
                q[i*width+j]=(cs*x-sn*y)*.125f;q[i*width+half+j]=(sn*x+cs*y)*.125f;
                x=src[dim+j];y=src[dim+half+j];
                k[i*width+j]=cs*x-sn*y;k[i*width+half+j]=sn*x+cs*y;
            }
            std::copy_n(src+2*dim,width,v+i*width);
        }
        for (int i=0;i<len;++i) {
            float peak=impossible;
            for (int j=0;j<len;++j) {
                float dot=0;
                #pragma omp simd reduction(+:dot)
                for (int t=0;t<width;++t) dot+=q[i*width+t]*k[j*width+t];
                scores[j]=dot;peak=max(peak,dot);
            }
            float total=0;
            #pragma omp simd reduction(+:total)
            for (int j=0;j<len;++j) {scores[j]=fastExp(scores[j]-peak);total+=scores[j];}
            float scale=1.f/total;
            float *dest=mixed.data()+size_t(s.start+i)*dim+h*width;
            std::fill_n(dest,width,0.f);
            for (int j=0;j<len;++j) {
                float p=scores[j]*scale;
                #pragma omp simd
                for (int t=0;t<width;++t) dest[t]+=p*v[j*width+t];
            }
            if (!recorded.empty() && i>0 && i+1<len) {
                int cell=(i-1)*n,stop=cell+n,j=1;
                while (cell<stop) {
                    int take=min(stop-cell,64-cell%64);
                    auto *dst=recorded.data()+(size_t(cell/64)*probe.channels+channel)*64+cell%64;
                    for (int k=0;k<take;++k) dst[k]=GeometryProbe::compress(scores[j+k]*scale);
                    cell+=take;j+=take;
                }
            }
        }
    }
    void batch(const vector<Sequence>& seq,vector<Segment>& segments,vector<Representation>& rep) const {
        int count=0;
        for (auto &s:segments) {s.start=count;count+=s.length();}
        int rows=(count+7)/8*8;
        vector<float> mixture(size_t(rows)*dim),normalized;
        vector<vector<uint8_t>> recorded(segments.size());
        vector<int> amino(rows,20);
        // Release the wide transformer work arrays before allocating frame pair features.
        {
            vector<float> x(mixture.size()),qkv,attention(x.size()),ff;
            for (size_t g=0;g<segments.size();++g) {
                const auto& s=segments[g];int n=s.hi-s.lo;
                if (frameModel) recorded[g].resize((size_t(n)*n+63)/64*64*probe.channels);
                std::copy_n(seq[s.id].aa.data()+s.lo,n,amino.data()+s.start+1);
                for (int i=0;i<n+2;++i) {
                    int tok=i==0 ? 0 : i==n+1 ? 2 : tokenFor(seq[s.id].residues[s.lo+i-1]);
                    for (int t=0;t<dim;++t) x[size_t(s.start+i)*dim+t]=.88f*token[tok*dim+t];
                }
            }
            for (size_t k=0;k<x.size();++k) mixture[k]=probe.mix[0]*x[k];
            for (int l=0;l<layers;++l) {
                const auto& block=layer[l];
                block.attnNorm.apply(x,rows,normalized);block.qkv.apply(normalized,rows,qkv);
                #pragma omp parallel for collapse(2) schedule(dynamic)
                for (int g=0;g<int(segments.size());++g) for (int h=0;h<heads;++h)
                    attend(segments[g],h,qkv,attention,recorded[g],l*heads+h);
                block.project.apply(attention,rows,x,true);block.mlpNorm.apply(x,rows,normalized);
                block.expand.apply(normalized,rows,ff);gelu(ff);block.contract.apply(ff,rows,x,true);
                const auto *state=&x;
                if (l+1==layers) {finalNorm.apply(x,rows,normalized);state=&normalized;}
                float weight=probe.mix[l+1];
                #pragma omp parallel for simd schedule(static)
                for (size_t k=0;k<mixture.size();++k) mixture[k]+=weight*(*state)[k];
            }
            head.apply(normalized,rows,ff);gelu(ff);headNorm.apply(ff,rows,normalized);
        }
        auto geometry=probe.sequenceFeatures(mixture,amino);
        vector<float>().swap(mixture);
        for (int g=0;g<int(segments.size());++g) {
            const auto& s=segments[g];auto& r=rep[s.id];
            const auto *features=geometry.data()+size_t(s.start+1)*384;
            std::copy_n(features+size_t(s.keepLo-s.lo)*384,size_t(s.keepHi-s.keepLo)*384,
                        r.hidden.data()+size_t(s.keepLo)*384);
            if (frameModel) {
                int length=s.hi-s.lo;
                auto pg=probe.pairFeatures(recorded[g],length,*frameModel);
                vector<uint8_t>().swap(recorded[g]);
                vector<float> refine,quality;
                auto frames=frameModel->predict(features,length,pg,8,&refine,&quality);
                std::copy_n(refine.data()+size_t(s.keepLo-s.lo)*384,size_t(s.keepHi-s.keepLo)*384,
                            r.refined.data()+size_t(s.keepLo)*384);
                std::copy_n(quality.data()+s.keepLo-s.lo,s.keepHi-s.keepLo,r.quality.data()+s.keepLo);
                for (int i=s.keepLo;i<s.keepHi;++i) {r.frames[i]=frames[i-s.lo];r.frames[i].segment=s.lo;}
            }
            for (int i=s.keepLo;i<s.keepHi;++i) {
                auto *from=normalized.data()+size_t(s.start+1+i-s.lo)*dim;
                for (int k=0;k<20;++k) {
                    int tok=tokenFor(alphabet[k]);float v=headBias[tok];
                    #pragma omp simd reduction(+:v)
                    for (int t=0;t<dim;++t) v+=from[t]*token[tok*dim+t];
                    r.prediction[i][k]=v;
                }
            }
        }
    }
public:
    ProteinEncoder(const string& file,const GeometryProbe& p,const FramePredictor* model):
        in(file),probe(p),frameModel(model) {
        auto dims=readData<int32_t>(in,3);dim=dims[0];layers=dims[1];heads=dims[2];
        if (dim!=probe.dim || layers!=probe.layers || dim!=heads*64 || layers*heads!=probe.channels)
            throw std::runtime_error("incompatible encoder and geometry parameters");
        token=readData<float>(in,33*dim);
        readData<float>(in,1+heads*layers); // unused contact-head coefficients
        finalNorm=LayerNorm(in,dim);
        for (int l=0;l<layers;++l) layer.emplace_back(in,dim);
        head=DenseLayer(in,dim,dim);headNorm=LayerNorm(in,dim);headBias=readData<float>(in,33);
        sine.resize((maxWindow+2)*32);cosine.resize(sine.size());
        for (int i=0;i<maxWindow+2;++i) for (int k=0;k<32;++k) {
            double angle=i*std::pow(10000.,-double(k)/32);
            sine[i*32+k]=std::sin(angle);cosine[i*32+k]=std::cos(angle);
        }
    }
    vector<Representation> encode(const vector<Sequence>& seq) const {
        vector<Representation> rep(seq.size());vector<Segment> group;
        int total=0,window=frameModel ? 640 : maxWindow;
        size_t bytes=0;
        for (int id=0;id<int(seq.size());++id) {
            int n=seq[id].aa.size();auto &r=rep[id];
            r.hidden.resize(size_t(n)*384);r.prediction.resize(n);
            if (frameModel) {r.refined.resize(size_t(n)*384);r.quality.resize(n);r.frames.resize(n);}
            for (int lo=0,keepLo=0;keepLo<n;) {
                int hi=min(n,lo+window),keepHi=hi==n ? n : hi-margin,len=hi-lo;
                size_t cost=frameModel ? size_t(len)*len*probe.channels : 0;
                if (!group.empty() && (total+len+2>2400 || bytes+cost>240000000)) {
                    batch(seq,group,rep);group.clear();total=0;bytes=0;
                }
                group.push_back({id,lo,hi,keepLo,keepHi});total+=len+2;bytes+=cost;
                keepLo=keepHi;lo=keepLo-margin;
            }
        }
        if (!group.empty()) batch(seq,group,rep);
        return rep;
    }
};
