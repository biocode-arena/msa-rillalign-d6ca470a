#include "consistency.h"
#include "fragments.h"
#include "prediction.h"
#include "structure_search.h"
#include "similarity.h"
#include <filesystem>
#include <memory>

struct FamilySignals {
    vector<Signals> sites;
    vector<PackedEmbedding> environment,refined;
    vector<Representation> chains;
    vector<vector<VoxelGrid>> spatialIndex;
};

static void describe(FamilySignals& data,const vector<Sequence>& seq,const string& dir,bool frames,
                     const vector<vector<PairQuality>>& quality,const Library& basic) {
    int n=seq.size();
    data.environment.resize(n);data.refined.resize(n);data.spatialIndex.resize(n);
    GeometryProbe probe(dir+"/probe.dat");
    std::unique_ptr<FramePredictor> geometry;
    if (frames) {
        geometry=std::make_unique<FramePredictor>(dir+"/frame.dat");
        geometry->loadConfidence(dir+"/confidence.dat");
    }
    {
        ProteinEncoder encoder(dir+"/encoder.dat",probe,geometry.get());
        data.chains=encodeClusters(encoder,seq,quality,basic);
    }
    auto packed=packEmbeddings(seq,data.chains);
    for (int i=0;i<n;++i) {
        data.sites[i].embed=std::move(packed[i]);
        mixPrediction(data.sites[i],data.chains[i],seq[i],.55f);
        vector<Column>().swap(data.chains[i].prediction);
        data.chains[i].hidden=std::move(data.chains[i].refined);
    }
    if (frames) {
        data.refined=packEmbeddings(seq,data.chains);
        data.environment=frameDescriptors(data.chains);
        #pragma omp parallel for schedule(dynamic)
        for (int i=0;i<n;++i) data.spatialIndex[i]=voxelize(data.chains[i].frames);
    }
    for (auto& r:data.chains) vector<float>().swap(r.hidden);
}

static Scoring chemistry() {
    Scoring cfg;cfg.temperature=.68f;cfg.gap=4.5f;cfg.extend=.38f;cfg.longGap=7.2f;
    cfg.longExt=.055f;cfg.endOpen=1.1f;cfg.endExt=.075f;
    return cfg;
}

static Sparse familyPair(const vector<Sequence>& seq,int a,int b,const FamilySignals& data,
                         const Scoring& cfg,bool expandedSearch,const Sparse& base) {
    const auto& x=seq[a];const auto& y=seq[b];
    const auto& sx=data.sites[a];const auto& sy=data.sites[b];
    int m=x.aa.size(),n=y.aa.size();
    if (size_t(m)*n>size_t(resourceLimit("RILL_PAIR_CELLS",4000000)))
        return corridorPosterior(x,y,sx,sy,cfg);
    auto em=emissions(x,y,sx,sy,cfg);
    addCosines(em,data.environment[a],data.environment[b],1.2f,.12f,cfg.temperature);
    addCosines(em,data.refined[a],data.refined[b],.8f,.14f,cfg.temperature);
    auto& ca=data.chains[a];auto& cb=data.chains[b];
    if (!ca.quality.empty() && !cb.quality.empty()) {
        for (int i=0;i<m;++i) for (int j=0;j<n;++j) {
            float u=ca.quality[i],v=cb.quality[j];
            float bias=u+v-1.1f-.8f*std::abs(u-v);
            em[size_t(i)*n+j]*=std::exp(1.4f*bias/cfg.temperature);
        }
    }
    auto post=pairPosterior(em,m,n,cfg);
    if (!data.spatialIndex[a].empty()) {
        if (expandedSearch && data.spatialIndex[a].size()==1 && data.spatialIndex[b].size()==1)
            post=structureMixture(em,ca.frames,cb.frames,data.spatialIndex[a],data.spatialIndex[b],post,3.f,cfg);
        else if (post.confidence()<.83f) {
            auto adjusted=em;
            frameEvidence(adjusted,ca.frames,cb.frames,post,3.f,cfg.temperature);
            post=pairPosterior(adjusted,m,n,cfg);
        }
    }
    post=mixSparse(post,base,.15f,.004f);
    auto fragments=fragmentLibrary(em,m,n,cfg);
    return mixSparse(post,fragments,.34f,.0045f);
}

static Alignment alignBackbone(const vector<Sequence>& s,const string& dataDir) {
    int n=s.size();
    if (n==1) return leaf(0,s.front().aa.size());
    size_t residues=0;for (const auto& seq:s) residues+=seq.aa.size();
    FamilySignals data;data.sites.resize(n);
    {
        ContextLibrary context(dataDir+"/context.dat");
        #pragma omp parallel for schedule(dynamic)
        for (int i=0;i<n;++i) data.sites[i]=makeSignals(s[i],context);
    }
    Library lib(n,vector<Sparse>(n));
    vector<vector<PairQuality>> quality(n,vector<PairQuality>(n));
    vector<vector<float>> sim(n,vector<float>(n)),dist(n,vector<float>(n));
    auto pairs=pairList(n);Scoring chemical=chemistry();
    bool neural=false;
    #pragma omp parallel for schedule(dynamic) reduction(||:neural)
    for (int k=0;k<int(pairs.size());++k) {
        auto [a,b]=pairs[k];int m=s[a].aa.size(),cols=s[b].aa.size();
        Sparse p;
        if (size_t(m)*cols>size_t(resourceLimit("RILL_PAIR_CELLS",4000000)))
            p=corridorPosterior(s[a],s[b],data.sites[a],data.sites[b],chemical);
        else p=pairPosterior(emissions(s[a],s[b],data.sites[a],data.sites[b],chemical),m,cols,chemical);
        if (n>28) p.limitRows(16);
        lib[b][a]=p.transpose();
        if (n>28) {lib[b][a].limitRows(16);p=lib[b][a].transpose();}
        auto q=assess(p,lib[b][a],s[a],s[b]);quality[a][b]=quality[b][a]=q;
        if (q.identity<.50f || q.coverage<.70f || q.confidence<.80f) neural=true;
        lib[a][b]=std::move(p);
    }
#if !defined(__AVX2__) && !defined(__AVX512F__)
    neural=neural && residues<=3000;
#endif
    size_t frameCells=0;
    for (const auto& chain:s) frameCells+=min<size_t>(chain.aa.size(),640)*chain.aa.size();
    if (neural) describe(data,s,dataDir,frameCells<=12000000,quality,lib);
    Scoring cfg;
    #pragma omp parallel for schedule(dynamic)
    for (int k=0;k<int(pairs.size());++k) {
        auto [a,b]=pairs[k];auto q=quality[a][b];
        if (neural && (q.identity<.76f || q.confidence<.88f || q.coverage<.80f)) {
            auto p=familyPair(s,a,b,data,cfg,n<=28 && residues<=12500,lib[a][b]);
            if (n>28) p.limitRows(16);
            lib[b][a]=p.transpose();
            if (n>28) {lib[b][a].limitRows(16);p=lib[b][a].transpose();}
            q=assess(p,lib[b][a],s[a],s[b]);lib[a][b]=std::move(p);
        }
        float related=.65f*q.confidence+.35f*std::sqrt(q.identity);
        sim[a][b]=sim[b][a]=related;dist[a][b]=dist[b][a]=1-related;
    }
    auto tree=guideTree(dist);auto weights=sequenceWeights(sim);
    int limit=n>32 ? 12 : 24;
    for (int i=0;i<2;++i) lib=consistency(lib,sim,weights,.32f,.006f,limit);
    ColumnModel columns{s,data.sites};
    return assemble(s,tree,lib,weights,Decode(),neural && residues<=11000 ? &columns : nullptr);
}

#include "backbone.h"

int main(int argc,char** argv) {
    try {
        if (argc!=4) throw std::runtime_error("usage: rill input.fasta output.afa threads");
        omp_set_dynamic(0);omp_set_num_threads(max(1,std::atoi(argv[3])));
        auto s=readFasta(argv[1]);
        string dir=std::filesystem::absolute(argv[0]).parent_path().string();
        writeFasta(argv[2],s,alignFamily(s,dir));
    } catch (const std::exception& e) {
        std::cerr<<"RillAlign: "<<e.what()<<'\n';return 1;
    }
}
