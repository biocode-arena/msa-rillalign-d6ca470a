#pragma once
#include "spatial_scores.h"

inline float axis(Point p,int k) { return k==0 ? p.x : k==1 ? p.y : p.z; }

struct Transform {
    Frame frame;
    float scale=1;
    Point map(Point p) const {return frame.rotate(p)*scale+frame.pos;}
};

inline array<float,4> principalQuaternion(double a[4][4]) {
    double v[4][4]={};
    for (int i=0;i<4;++i) v[i][i]=1;
    for (int step=0;step<27;++step) {
        int p=0,q=1;
        for (int i=0;i<4;++i) for (int j=i+1;j<4;++j)
            if (std::abs(a[i][j])>std::abs(a[p][q])) {p=i; q=j;}
        if (std::abs(a[p][q])<1e-9) break;
        double theta=(a[q][q]-a[p][p])/(2*a[p][q]);
        double t=std::copysign(1.,theta)/(std::abs(theta)+std::sqrt(1+theta*theta));
        double c=1/std::sqrt(1+t*t),s=t*c,k=a[p][q];
        a[p][p]-=t*k; a[q][q]+=t*k; a[p][q]=a[q][p]=0;
        for (int i=0;i<4;++i) {
            if (i!=p && i!=q) {
                double x=a[i][p],y=a[i][q];
                a[i][p]=a[p][i]=c*x-s*y; a[i][q]=a[q][i]=s*x+c*y;
            }
            double x=v[i][p],y=v[i][q];
            v[i][p]=c*x-s*y; v[i][q]=s*x+c*y;
        }
    }
    int best=0;for (int i=1;i<4;++i) if (a[i][i]>a[best][best]) best=i;
    return {float(v[0][best]),float(v[1][best]),float(v[2][best]),float(v[3][best])};
}

inline Transform superpose(const vector<Frame>& a,const vector<Frame>& b,
                           const vector<Landmark>& anchors,const vector<float>& weight) {
    double total=1e-15;
    Point ac,bc;
    for (size_t k=0;k<anchors.size();++k) {
        auto p=anchors[k]; float w=weight[k];
        total+=w; ac=ac+a[p.a].pos*w; bc=bc+b[p.b].pos*w;
    }
    ac=ac*float(1/total); bc=bc*float(1/total);
    double h[3][3]={},va=0,vb=0;
    for (size_t k=0;k<anchors.size();++k) if (weight[k]>1e-9) {
        auto p=anchors[k];float w=weight[k];
        const Frame &fa=a[p.a],&fb=b[p.b];
        Point u=fa.pos-ac,v=fb.pos-bc; va+=w*u.norm2(); vb+=w*v.norm2();
        for (int r=0;r<3;++r) for (int c=0;c<3;++c) {
            float orient=0;
            for (int t=0;t<3;++t) orient+=fa.r[r*3+t]*fb.r[c*3+t];
            h[r][c]+=w*(axis(u,r)*axis(v,c)+2.0f*orient);
        }
    }
    double k[4][4]={
        {h[0][0]+h[1][1]+h[2][2],h[1][2]-h[2][1],h[2][0]-h[0][2],h[0][1]-h[1][0]},
        {h[1][2]-h[2][1],h[0][0]-h[1][1]-h[2][2],h[0][1]+h[1][0],h[0][2]+h[2][0]},
        {h[2][0]-h[0][2],h[0][1]+h[1][0],h[1][1]-h[0][0]-h[2][2],h[1][2]+h[2][1]},
        {h[0][1]-h[1][0],h[0][2]+h[2][0],h[1][2]+h[2][1],h[2][2]-h[0][0]-h[1][1]}};
    auto q=principalQuaternion(k);
    Transform out; out.frame.r=Frame::rotation(q[0],q[1],q[2],q[3]);
    out.scale=std::clamp(float(std::sqrt((vb+15*total)/(va+15*total))),0.9f,1.12f);
    out.frame.pos=bc-out.frame.rotate(ac)*out.scale;
    return out;
}


inline float match3d(Point pos,const Frame& rotated,const Frame& target,float radius2) {
    float similarity=radius2/(radius2+(pos-target.pos).norm2());
    float trace=0;
    for (int k=0;k<9;++k) trace+=rotated.r[k]*target.r[k];
    float orient=std::clamp((1+trace)*0.25f,0.f,1.f);
    return similarity*(.52f+.48f*orient);
}

inline Frame rotateFrame(const Frame& f,const Transform &t) {
    Frame out;out.pos=t.map(f.pos);
    for (int col=0;col<3;++col) {
        auto u=t.frame.rotate({f.r[col],f.r[3+col],f.r[6+col]});
        out.r[col]=u.x; out.r[3+col]=u.y; out.r[6+col]=u.z;
    }
    return out;
}

inline Transform robustTransform(const vector<Frame>& a,const vector<Frame>& b,
                                 const vector<Landmark>& anchors) {
    int n=anchors.size();
    vector<float> base(n),w(n);
    for (int k=0;k<n;++k) base[k]=anchors[k].weight;
    Transform best=superpose(a,b,anchors,base); float bestScore=-1;
    for (int seed=-1;seed<n;seed+=max(1,n/16)) {
        Transform t=best;
        if (seed>=0) {
            for (int k=0;k<n;++k) w[k]=std::abs(k-seed)<=2 ? base[k] : 0;
            t=superpose(a,b,anchors,w);
        }
        float score=0;
        for (auto p:anchors) {
            float sq=(t.map(a[p.a].pos)-b[p.b].pos).norm2();
            score+=p.weight*25.f/(25.f+sq);
        }
        if (score>bestScore) {bestScore=score;best=t;}
    }
    for (int step=0;step<4;++step) {
        for (int k=0;k<n;++k) {
            auto p=anchors[k];float sq=(best.map(a[p.a].pos)-b[p.b].pos).norm2();
            float f=36.f/(36.f+sq);
            w[k]=base[k]*f*f;
        }
        best=superpose(a,b,anchors,w);
    }
    return best;
}

inline void fitSegment(vector<float>& em,const vector<Frame>& a,const vector<Frame>& b,
                       const vector<Landmark>& anchors,float gain,float temp) {
    auto first=anchors.front();
    int alo=first.a,ahi=first.a+1,blo=first.b,bhi=first.b+1;
    while (alo>0 && a[alo-1].segment==a[first.a].segment) --alo;
    while (ahi<int(a.size()) && a[ahi].segment==a[first.a].segment) ++ahi;
    while (blo>0 && b[blo-1].segment==b[first.b].segment) --blo;
    while (bhi<int(b.size()) && b[bhi].segment==b[first.b].segment) ++bhi;
    Transform global=robustTransform(a,b,anchors),local=global;
    vector<float> base(anchors.size()),weight(anchors.size());
    float locality=0.6f,d0=4.5f,offset=0.20f;
    float support=0,sw=0;
    for (auto p:anchors) {
        support+=p.weight*36.f/(36.f+(global.map(a[p.a].pos)-b[p.b].pos).norm2());
        sw+=p.weight;
    }
    float confidence=min(1.f,float(anchors.size())/8)*std::clamp(0.3f+1.1f*support/max(.01f,sw),.3f,1.f);
    for (int i=alo;i<ahi;++i) {
        if (locality && (i-alo)%6==0) {
            int center=min(ahi-1,i+2);
            for (int k=0;k<int(anchors.size());++k) {
                auto p=anchors[k];
                float sq=(a[center].pos-a[p.a].pos).norm2();
                float region=100.f/(100.f+sq);
                float ds=(p.a-center)/18.f;
                base[k]=p.weight*(0.005f+region*region+0.35f/(1.f+ds*ds*ds*ds));
                weight[k]=base[k];
            }
            for (int round=0;round<3;++round) {
                local=superpose(a,b,anchors,weight);
                for (int k=0;k<int(anchors.size());++k) {
                    auto p=anchors[k];
                    float e=(local.map(a[p.a].pos)-b[p.b].pos).norm2();
                    float ok=36.f/(36.f+e);
                    weight[k]=base[k]*ok*ok;
                }
            }
        }
        Frame fg=rotateFrame(a[i],global),fl=rotateFrame(a[i],local);
        for (int j=blo;j<bhi;++j) {
            float g=match3d(fg.pos,fg,b[j],d0*d0),l=match3d(fl.pos,fl,b[j],d0*d0);
            float s=(1-locality)*g+locality*l;
            em[size_t(i)*b.size()+j]*=std::exp(gain*confidence*(s-offset)/temp);
        }
    }
}

inline void frameEvidence(vector<float>& em,const vector<Frame>& a,const vector<Frame>& b,
                          const Sparse& prior,float gain,float temp) {
    if (!gain || a.empty() || b.empty()) return;
    vector<vector<Landmark>> groups;
    for (auto p:landmarks(prior)) {
        auto g=std::find_if(groups.begin(),groups.end(),[&](const auto& v) {
            return a[p.a].segment==a[v[0].a].segment && b[p.b].segment==b[v[0].b].segment;
        });
        if (g==groups.end()) groups.push_back({p}); else g->push_back(p);
    }
    for (auto &group:groups) if (group.size()>=3) fitSegment(em,a,b,group,gain,temp);
}

// Describe backbone geometry and the density of other residues on two shells
// around each local backbone frame.
inline vector<PackedEmbedding> frameDescriptors(const vector<Representation>& rep) {
    vector<Point> directions;
    for (int x=-1;x<=1;++x) for (int y=-1;y<=1;++y) for (int z=-1;z<=1;++z) if (x||y||z) {
        Point p{float(x),float(y),float(z)};directions.push_back(p*(1.f/std::sqrt(p.norm2())));
    }
    const int dim=6*12+4*directions.size();
    vector<vector<float>> values(rep.size());
    vector<double> mean(dim),var(dim); int total=0;
    for (int a=0;a<int(rep.size());++a) {
        const auto &frames=rep[a].frames; int n=frames.size(); auto &v=values[a];
        v.resize(size_t(n)*dim);
        for (int i=0;i<n;++i) {
            float *r=v.data()+size_t(i)*dim;int k=0;
            for (int offset:{-4,-2,-1,1,2,4}) {
                int j=std::clamp(i+offset,0,n-1);
                if (frames[j].segment!=frames[i].segment) j=i;
                Point delta=frames[i].local(frames[j].pos)*(0.18f/std::sqrt(float(std::abs(offset))));
                r[k++]=delta.x; r[k++]=delta.y; r[k++]=delta.z;
                for (int t=0;t<3;++t) {
                    auto axis=frames[i].unrotate({frames[j].r[t],frames[j].r[3+t],frames[j].r[6+t]});
                    r[k++]=axis.x; r[k++]=axis.y; r[k++]=axis.z;
                }
            }
            for (int j=max(0,i-700);j<min(n,i+701);++j) {
                if (std::abs(j-i)<=3 || frames[j].segment!=frames[i].segment) continue;
                Point d=frames[i].local(frames[j].pos);float sq=d.norm2();
                if (sq>=19.f*19.f || sq<0.01f) continue;
                float length=std::sqrt(sq);d=d*(1.f/length);
                float close=max(0.f,1.f-std::abs(length-6.5f)/6.5f),far=max(0.f,1.f-std::abs(length-12.5f)/6.5f);
                int idx=72+(j<i ? 0 : 52);
                for (int t=0;t<26;++t) {
                    float angle=max(0.f,(dot(d,directions[t])-0.35f)/0.65f);
                    float w=angle*angle*angle;
                    r[idx+t]+=w*close; r[idx+26+t]+=w*far;
                }
            }
            for (int t=72;t<dim;++t) r[t]=std::log1p(r[t]);
            for (int t=0;t<dim;++t) {mean[t]+=r[t];var[t]+=r[t]*r[t];}
            ++total;
        }
    }
    for (int i=0;i<dim;++i) { mean[i]/=max(total,1); var[i]=1/std::sqrt(max(.03,var[i]/max(total,1)-mean[i]*mean[i])); }
    vector<PackedEmbedding> out(rep.size());
    for (int a=0;a<int(rep.size());++a) {
        auto& v=values[a];
        for (size_t k=0;k<v.size();++k)
            v[k]=std::clamp(float((v[k]-mean[k%dim])*var[k%dim]),-3.f,3.f);
        out[a]=packVectors(v,rep[a].frames.size(),dim);
    }
    return out;
}
