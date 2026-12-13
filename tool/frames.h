#pragma once
#include "neural.h"

struct Point {
    float x=0,y=0,z=0;
    Point operator+(Point b) const { return {x+b.x,y+b.y,z+b.z}; }
    Point operator-(Point b) const { return {x-b.x,y-b.y,z-b.z}; }
    Point operator*(float b) const { return {x*b,y*b,z*b}; }
    float norm2() const { return x*x+y*y+z*z; }
};
inline float dot(Point a,Point b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
inline Point cross(Point a,Point b) {return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}

struct Frame {
    array<float,9> r{1,0,0,0,1,0,0,0,1};
    Point pos;
    int segment=0;
    Point rotate(Point p) const {
        return {r[0]*p.x+r[1]*p.y+r[2]*p.z,r[3]*p.x+r[4]*p.y+r[5]*p.z,r[6]*p.x+r[7]*p.y+r[8]*p.z};
    }
    Point unrotate(Point p) const {
        return {r[0]*p.x+r[3]*p.y+r[6]*p.z,r[1]*p.x+r[4]*p.y+r[7]*p.z,r[2]*p.x+r[5]*p.y+r[8]*p.z};
    }
    Point local(Point global) const {return unrotate(global-pos);}
    Point global(Point local) const {return rotate(local)+pos;}
    static array<float,9> rotation(float a,float b,float c,float d) {
        float scale=2.f/(a*a+b*b+c*c+d*d);
        return {1-scale*(c*c+d*d),scale*(b*c-a*d),scale*(b*d+a*c),
                scale*(b*c+a*d),1-scale*(b*b+d*d),scale*(c*d-a*b),
                scale*(b*d-a*c),scale*(c*d+a*b),1-scale*(b*b+c*c)};
    }
    void update(const float *delta) {
        pos=global({delta[3],delta[4],delta[5]});
        auto m=rotation(1.f,delta[0],delta[1],delta[2]);
        array<float,9> old=r;
        for (int i=0;i<3;++i) for (int j=0;j<3;++j)
            r[3*i+j]=old[3*i]*m[j]+old[3*i+1]*m[3+j]+old[3*i+2]*m[6+j];
    }
};

struct PairGeometry {
    int length;
    vector<int8_t> info;
    vector<float> scale,attentionBias;
    explicit PairGeometry(int n):length(n),info(size_t(n)*n*128),scale(size_t(n)*n),
                                  attentionBias(size_t(n)*n*12) {}
};

struct FramePredictor {
    DenseLayer pairProject;
    vector<float> relative;
    LayerNorm pairNorm;
    DenseLayer attentionBias,input,qkv;
    vector<float> pointGain;
    DenseLayer combine;
    LayerNorm stateNorm;
    DenseLayer mlp1,mlp2,mlp3;
    LayerNorm mlpNorm;
    DenseLayer move;
    LayerNorm confNorm;
    vector<float> confWeight,confBias;
    void loadConfidence(const string& file) {
        std::ifstream in(file,std::ios::binary);
        confNorm=LayerNorm(in,384);confWeight=readData<float>(in,50*384);confBias=readData<float>(in,50);
    }

    explicit FramePredictor(const string &path) {
        std::ifstream f(path,std::ios::binary);
        pairProject=DenseLayer(f,128,128); relative=readData<float>(f,65*128);
        pairNorm=LayerNorm(f,128); attentionBias=DenseLayer(f,128,16);
        input=DenseLayer(f,384,384);
        qkv=DenseLayer(f,384,1152); pointGain=readData<float>(f,12);
        for (auto &p:pointGain) p=std::log1p(std::exp(p))*(0.5f*std::sqrt(1.f/(3.f*4.5f*4.f)));
        combine=DenseLayer(f,2112,384); stateNorm=LayerNorm(f,384);
        mlp1=DenseLayer(f,384,384); mlp2=DenseLayer(f,384,384); mlp3=DenseLayer(f,384,384);
        mlpNorm=LayerNorm(f,384); move=DenseLayer(f,384,16);
    }

    void projectPairs(const vector<float>& h,int rows,int count,int first,PairGeometry& pg) const {
        vector<float> z,zn,bias;
        pairProject.apply(h,rows,z);
        #pragma omp parallel for schedule(static)
        for (int r=0;r<count;++r) {
            int query=(first+r)/pg.length,key=(first+r)%pg.length;
            const float* rel=relative.data()+(32+std::clamp(query-key,-32,32))*128;
            float *p=z.data()+size_t(r)*128;
            for (int k=0;k<128;++k) p[k]+=rel[k];
        }
        pairNorm.apply(z,rows,zn);attentionBias.apply(zn,rows,bias);
        #pragma omp parallel for schedule(static)
        for (int r=0;r<count;++r) {
            int query=(first+r)/pg.length,key=(first+r)%pg.length;
            size_t target=size_t(key)*pg.length+query;
            const auto *p=zn.data()+size_t(r)*128;float peak=1e-5f;
            for (int t=0;t<128;++t) peak=max(peak,std::abs(p[t]));
            pg.scale[target]=peak/127.f;
            for (int t=0;t<128;++t) pg.info[target*128+t]=int8_t(std::nearbyint(p[t]*(127.f/peak)));
            for (int t=0;t<12;++t) pg.attentionBias[target*12+t]=bias[size_t(r)*16+t]*.577350269f;
        }
    }

    vector<Frame> predict(const float *encoded,int len,const PairGeometry& pairInfo,int blockCount,
                          vector<float>* refined=nullptr,vector<float>* confidence=nullptr) const {
        constexpr int hcount=12,sc=16;
        int rows=(len+7)/8*8;
        vector<float> feat(size_t(rows)*384),state,q,ipa(size_t(rows)*2112),scratch,u,v,delta;
        std::copy_n(encoded,size_t(len)*384,feat.begin());
        input.apply(feat,rows,state);
        vector<Frame> frames(len);
        vector<Point> qs(size_t(len)*hcount*4),ks(qs.size()),vs(size_t(len)*hcount*8);
        for (int round=0;round<blockCount;++round) {
            qkv.apply(state,rows,q);
            #pragma omp parallel for schedule(static)
            for (int i=0;i<len;++i) {
                const float *qp=q.data()+size_t(i)*1152+576,*kp=qp+144;
                for (int h=0;h<hcount;++h) {
                    for (int p=0;p<4;++p) {
                        int x=h*4+p;
                        qs[(i*hcount+h)*4+p]=frames[i].global({qp[x],qp[x+48],qp[x+96]});
                    }
                    for (int p=0;p<12;++p) {
                        int x=h*12+p;
                        Point v=frames[i].global({kp[x],kp[x+144],kp[x+288]});
                        if (p<4) ks[(i*hcount+h)*4+p]=v; else vs[(i*hcount+h)*8+p-4]=v;
                    }
                }
            }
            #pragma omp parallel for schedule(static)
            for (int i=0;i<len;++i) {
                vector<float> weight(len);
                const float *query=q.data()+size_t(i)*1152;
                float *dest=ipa.data()+size_t(i)*2112;
                for (int h=0;h<hcount;++h) {
                    float best=impossible;
                    for (int j=0;j<len;++j) {
                        const float *key=q.data()+size_t(j)*1152+192+h*32;
                        float sum=0;
                        #pragma omp simd reduction(+:sum)
                        for (int k=0;k<sc;++k) sum+=query[h*sc+k]*key[k];
                        float ds=0;
                        for (int p=0;p<4;++p) ds+=(qs[(i*12+h)*4+p]-ks[(j*12+h)*4+p]).norm2();
                        size_t ij=size_t(i)*len+j;
                        float score=sum*0.144337567f+pairInfo.attentionBias[ij*12+h]-ds*pointGain[h];
                        weight[j]=score; best=max(best,score);
                    }
                    float sum=0;
                    #pragma omp simd reduction(+:sum)
                    for (int j=0;j<len;++j) { weight[j]=fastExp(weight[j]-best); sum+=weight[j]; }
                    float inv=1.f/sum;
                    array<float,16> scalar{}; array<Point,8> points{}; array<float,128> pair{};
                    for (int j=0;j<len;++j) {
                        float w=weight[j]*inv;
                        if (w<0.000001f) continue;
                        const float *value=q.data()+size_t(j)*1152+192+h*32+16;
                        for (int k=0;k<16;++k) scalar[k]+=w*value[k];
                        for (int p=0;p<8;++p) points[p]=points[p]+vs[(j*12+h)*8+p]*w;
                        size_t ij=size_t(i)*len+j;
                        float scale=w*pairInfo.scale[ij];
                        const int8_t *info=pairInfo.info.data()+128*ij;
                        #pragma omp simd
                        for (int k=0;k<128;++k) pair[k]+=scale*info[k];
                    }
                    std::copy(scalar.begin(),scalar.end(),dest+16*h);
                    for (int p=0;p<8;++p) {
                        Point local=frames[i].local(points[p]);
                        int k=192+h*8+p;
                        dest[k]=local.x; dest[k+96]=local.y; dest[k+192]=local.z;
                        dest[k+288]=std::sqrt(local.norm2()+1e-8f);
                    }
                    std::copy(pair.begin(),pair.end(),dest+576+128*h);
                }
            }
            combine.apply(ipa,rows,state,true);
            stateNorm.apply(state,rows,scratch);
            mlp1.apply(scratch,rows,u);
            for (auto &x:u) x=max(0.f,x);
            mlp2.apply(u,rows,v); for (auto &x:v) x=max(0.f,x);
            mlp3.apply(v,rows,scratch,true);
            mlpNorm.apply(scratch,rows,state);
            move.apply(state,rows,delta);
            for (int i=0;i<len;++i) frames[i].update(delta.data()+16*i);
        }
        if (refined) refined->assign(state.begin(),state.begin()+size_t(len)*384);
        if (confidence && !confWeight.empty()) {
            confNorm.apply(state,rows,scratch);confidence->resize(len);
            for (int i=0;i<len;++i) {
                array<float,50> logits;
                for (int t=0;t<50;++t) {
                    float sum=confBias[t];
                    #pragma omp simd reduction(+:sum)
                    for (int k=0;k<384;++k) sum+=scratch[size_t(i)*384+k]*confWeight[t*384+k];
                    logits[t]=sum;
                }
                float peak=*std::max_element(logits.begin(),logits.end()),total=0,expect=0;
                for (int t=0;t<50;++t) {
                    float p=fastExp(logits[t]-peak);total+=p;expect+=p*(t+.5f)/50.f;
                }
                (*confidence)[i]=expect/total;
            }
        }
        for (auto &r:frames) r.pos=r.pos*10.f;
        return frames;
    }
};
