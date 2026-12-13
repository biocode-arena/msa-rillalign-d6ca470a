#pragma once

inline vector<vector<float>> sketchDistances(const vector<Sequence>& s) {
    int n=s.size();
    vector<vector<int>> codes(n);
    for (int i=0;i<n;++i) {codes[i]=words(s[i].aa,4);std::sort(codes[i].begin(),codes[i].end());}
    vector<vector<float>> d(n,vector<float>(n));
    for (int i=0;i<n;++i) for (int j=i+1;j<n;++j) {
        const auto& a=codes[i];const auto& b=codes[j];
        size_t x=0,y=0;int shared=0;
        while (x<a.size() && y<b.size()) {
            if (a[x]==b[y]) {++x;++y;++shared;}
            else if (a[x]<b[y]) ++x;else ++y;
        }
        float overlap=shared/float(max<size_t>(1,min(a.size(),b.size())));
        float ratio=float(min(a.size(),b.size())+1)/(max(a.size(),b.size())+1);
        d[i][j]=d[j][i]=1.f-std::sqrt(overlap)*(.75f+.25f*ratio);
    }
    return d;
}

inline vector<int> representatives(const vector<Sequence>& s,const vector<vector<float>>& d,
                                   int limit,size_t residues,int maxLen) {
    int n=s.size();
    vector<int> lens;
    for (const auto& seq:s) lens.push_back(seq.aa.size());
    std::sort(lens.begin(),lens.end());
    int med=lens[n/2];
    vector<float> central(n),nearest(n,1);
    vector<char> used(n);
    for (int i=0;i<n;++i) {
        for (int j=0;j<n;++j) central[i]+=1-d[i][j];
        central[i]/=n;
        central[i]-=.12f*std::abs(std::log(float(s[i].aa.size()+1)/(med+1)));
    }
    vector<int> keep;
    while (int(keep.size())<limit) {
        int best=-1;float highest=-1e10f;
        for (int i=0;i<n;++i) if (!used[i] && s[i].aa.size()<=size_t(maxLen) && s[i].aa.size()<=residues) {
            float value=keep.empty() ? central[i] : nearest[i]+.18f*central[i];
            if (value>highest) {best=i;highest=value;}
        }
        if (best<0) break;
        keep.push_back(best);used[best]=1;residues-=s[best].aa.size();
        for (int i=0;i<n;++i) nearest[i]=min(nearest[i],d[i][best]);
    }
    if (keep.empty()) {
        int best=0;
        for (int i=1;i<n;++i) if (central[i]>central[best]) best=i;
        keep.push_back(best);
    }
    std::sort(keep.begin(),keep.end());
    return keep;
}

// Coordinate-independent profile evidence supplements representative pairs
// when a newly placed chain is distant from all of its selected neighbors.
inline Sparse placementProfile(const Sequence& query,const Signals& sig,const vector<int>& near,
                              const vector<Sequence>& core,const vector<Signals>& targets,
                              const vector<vector<int>>& coords,int width,vector<int>& columns) {
    int m=query.aa.size();
    vector<Column> freq(width);vector<float> coverage(width);
    for (int k=0;k<int(near.size());++k) {
        int id=near[k];float w=1.f/std::sqrt(float(k+1));
        for (int r=0;r<int(core[id].aa.size());++r) {
            int c=coords[id][r],aa=core[id].aa[r];coverage[c]+=w;
            for (int t=0;t<20;++t) freq[c][t]+=.48f*w*targets[id].cs[r][t];
            if (aa<20) freq[c][aa]+=.52f*w;
            else for (int t=0;t<20;++t) freq[c][t]+=.52f*w*bg[t];
        }
    }
    for (int c=0;c<width;++c) if (coverage[c]>=.6f) {
        columns.push_back(c);
        for (int t=0;t<20;++t) freq[c][t]/=coverage[c];
    }
    int n=columns.size();
    if (!n || size_t(m)*n>2500000) return {};
    Scoring cfg;cfg.temperature=.78f;cfg.gap=5.2f;cfg.extend=.38f;
    cfg.longGap=8.5f;cfg.longExt=.06f;cfg.endOpen=1.2f;cfg.endExt=.065f;
    vector<float> em(size_t(m)*n);
    for (int i=0;i<m;++i) {
        Column odds=sig.cs[i];for (int t=0;t<20;++t) odds[t]/=bg[t];
        for (int j=0;j<n;++j) {
            int c=columns[j];float overlap=0;int aa=query.aa[i];
            for (int t=0;t<20;++t) overlap+=odds[t]*freq[c][t];
            float specific=aa<20 ? std::log(.025f+.975f*freq[c][aa]/bg[aa]) : 0;
            float score=.75f*specific+.85f*std::log(.035f+.965f*overlap)+.06f;
            em[size_t(i)*n+j]=std::exp(score/cfg.temperature);
        }
    }
    return pairPosterior(em,m,n,cfg);
}

// Align each extra chain against several representatives, then decode its
// match probabilities in the coordinate system of the shared backbone.
inline Path placeSequence(const Sequence& query,const Signals& sig,const vector<int>& near,
                          const vector<Sequence>& skeleton,const vector<Signals>& targets,
                          const vector<vector<int>>& coordinates,int width) {
    int m=query.aa.size();
    vector<Sparse> evidence;
    vector<float> weights;
    Scoring cfg;cfg.temperature=.75f;cfg.gap=5;cfg.extend=.4;cfg.longGap=8;cfg.longExt=.07;
    int best=0;float maxWeight=-1,bestIdentity=0;
    for (int id:near) {
        const auto& other=skeleton[id];
        size_t cells=size_t(m)*other.aa.size();
        if (cells>size_t(resourceLimit("RILL_PAIR_CELLS",4000000)))
            evidence.push_back(corridorPosterior(query,other,sig,targets[id],cfg));
        else evidence.push_back(pairPosterior(emissions(query,other,sig,targets[id],cfg),m,other.aa.size(),cfg));
        const auto &p=evidence.back();float confidence=p.confidence();
        double matched=0,identical=0;
        for (int i=0;i<p.nr;++i) for (int k=p.offsets[i];k<p.offsets[i+1];++k) {
            auto e=p.cells[k];matched+=e.p;
            if (query.aa[i]==other.aa[e.col]) identical+=e.p;
        }
        float identity=float(identical/max(1.,matched));bestIdentity=max(bestIdentity,identity);
        float w=.04f+confidence*confidence*(.25f+4*identity*identity);
        weights.push_back(w);
        if (w>maxWeight) {best=evidence.size()-1;maxWeight=w;}
    }
    float total=std::accumulate(weights.begin(),weights.end(),0.f);
    vector<int> profileColumns;Sparse shared;
    float profileWeight=0;
    if (near.size()>1 && bestIdentity<.80f) {
        shared=placementProfile(query,sig,near,skeleton,targets,coordinates,width,profileColumns);
        if (shared.nr) profileWeight=std::clamp(.7f-bestIdentity,.08f,.46f);
    }
    auto anchors=bestAnchors(evidence[best],nullptr,&coordinates[near[best]]);
    if (shared.nr && shared.confidence()>1.18f*evidence[best].confidence())
        anchors=bestAnchors(shared,nullptr,&profileColumns);
    int radius=size_t(m)*width<2500000 ? width : max(32,min(180,2000000/max(m,1)));
    Band band(m,width,anchors,radius);
    vector<float> cells(band.offset.back());
    for (int h=0;h<int(near.size());++h) {
        const auto &p=evidence[h];const auto &map=coordinates[near[h]];
        float w=(1-profileWeight)*weights[h]/total;
        for (int i=0;i<m;++i) for (int k=p.offsets[i];k<p.offsets[i+1];++k) {
            auto e=p.cells[k];int j=1+map[e.col];
            if (band.contains(i+1,j)) cells[band.index(i+1,j)]+=w*e.p;
        }
    }
    if (profileWeight>0) for (int i=0;i<m;++i) {
        for (int k=shared.offsets[i];k<shared.offsets[i+1];++k) {
            auto e=shared.cells[k];int j=profileColumns[e.col]+1;
            if (band.contains(i+1,j)) cells[band.index(i+1,j)]+=profileWeight*e.p;
        }
    }
    vector<float> a(m,1),b(width,1);
    return bandPath(band,a,b,.1f,.007f,.12f,[&](int i,int j){
        return cells[band.index(i+1,j+1)]-.018f;
    });
}

inline Alignment insertExtra(const vector<Sequence>& s,const vector<int>& core,const vector<Sequence>& skeleton,
                             const Alignment& aln,const vector<vector<float>>& d,const string& dataDir) {
    int n=s.size(),width=aln.width();
    vector<vector<int>> coordinates(core.size());
    vector<int> coreRow(n,-1),extra;
    for (int r=0;r<int(aln.ids.size());++r) {
        int id=aln.ids[r];coreRow[core[id]]=r;
        for (int j=0;j<width;++j) if (aln.positions[r][j]>=0) coordinates[id].push_back(j);
    }
    for (int i=0;i<n;++i) if (coreRow[i]<0) extra.push_back(i);
    ContextLibrary context(dataDir+"/context.dat");
    vector<Signals> targets(core.size());
    #pragma omp parallel for schedule(dynamic)
    for (int i=0;i<int(core.size());++i) targets[i]=makeSignals(skeleton[i],context);
    vector<Path> paths(n);
    #pragma omp parallel for schedule(dynamic)
    for (int r=0;r<int(extra.size());++r) {
        int id=extra[r];vector<int> near(core.size());
        std::iota(near.begin(),near.end(),0);
        int count=min<int>(6,near.size());
        float nearest=1;for (int c:core) nearest=min(nearest,d[id][c]);
        if (nearest<.36f) count=min(3,count);
        std::partial_sort(near.begin(),near.begin()+count,near.end(),[&](int x,int y){
            return pair<float,int>{d[id][core[x]],x}<pair<float,int>{d[id][core[y]],y};
        });near.resize(count);
        auto signals=makeSignals(s[id],context);
        paths[id]=placeSequence(s[id],signals,near,skeleton,targets,coordinates,width);
    }
    vector<int> inserts(width+1);
    for (int id:extra) {
        int j=0,run=0;
        for (auto step:paths[id]) {
            if (step==Left) {++run;inserts[j]=max(inserts[j],run);}
            else {++j;run=0;}
        }
    }
    vector<int> column(width+1);
    for (int j=0;j<=width;++j) column[j]=(j ? column[j-1]+1 : 0)+inserts[j];
    Alignment out;
    for (int id=0;id<n;++id) {
        out.ids.push_back(id);
        out.positions.emplace_back(column[width],-1);
        auto &row=out.positions.back();
        if (coreRow[id]>=0) {
            for (int j=0;j<width;++j) row[column[j]]=aln.positions[coreRow[id]][j];
        } else {
            int j=0,pos=0;auto& path=paths[id];
            for (size_t t=0;t<path.size();) {
                if (path[t]==Left) {
                    size_t start=t;while (t<path.size() && path[t]==Left) ++t;
                    int cursor=column[j]-(j==0 ? int(t-start) : inserts[j]);
                    for (size_t k=start;k<t;++k) row[cursor++]=pos++;
                } else {
                    if (path[t]==Both) row[column[j]]=pos++;
                    ++j;++t;
                }
            }
        }
    }
    return out;
}

inline Alignment alignFamily(const vector<Sequence>& input,const string& dataDir) {
    vector<Sequence> seq;
    vector<int> unique(input.size(),-1);
    std::unordered_map<string,int> seen;
    size_t total=0,longest=0;
    for (int i=0;i<int(input.size());++i) if (!input[i].residues.empty()) {
        auto result=seen.emplace(input[i].residues,int(seq.size()));
        unique[i]=result.first->second;
        if (result.second) {seq.push_back(input[i]);total+=input[i].aa.size();longest=max(longest,input[i].aa.size());}
    }
    Alignment primary;
    int n=seq.size(),limit=int(resourceLimit("RILL_BACKBONE",54)),maxLen=int(resourceLimit("RILL_CHAIN_LIMIT",3200));
    size_t budget=size_t(resourceLimit("RILL_RESIDUES",22000));
    if (n==1) primary=leaf(0,seq[0].aa.size());
    else if (n && n<=limit && total<=budget && longest<=size_t(maxLen)) primary=alignBackbone(seq,dataDir);
    else if (n) {
        auto d=sketchDistances(seq);
        auto keep=representatives(seq,d,limit,budget,maxLen);
        vector<Sequence> skeleton;for (int id:keep) skeleton.push_back(seq[id]);
        auto aln=alignBackbone(skeleton,dataDir);
        primary=insertExtra(seq,keep,skeleton,aln,d,dataDir);
    }
    if (seq.size()==input.size()) return primary;
    vector<int> map(n);
    for (int r=0;r<int(primary.ids.size());++r) map[primary.ids[r]]=r;
    Alignment out;
    for (int i=0;i<int(input.size());++i) {
        out.ids.push_back(i);
        if (unique[i]<0) out.positions.emplace_back(primary.width(),-1);
        else out.positions.push_back(primary.positions[map[unique[i]]]);
    }
    return out;
}
