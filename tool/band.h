#pragma once
#include "base.h"
#include <unordered_map>

// Five-letter words in a reduced alphabet anchor the search in long chains.
inline vector<int> words(const vector<int>& aa,int k) {
    constexpr int groups[21]={0,1,2,3,4,2,3,5,6,7,7,1,7,8,9,10,10,8,8,7,11};
    int modulus=1;
    for (int i=1;i<k;++i) modulus*=12;
    vector<int> code;
    int current=0;
    for (int i=0;i<int(aa.size());++i) {
        current=(current%modulus)*12+groups[aa[i]];
        if (i+1>=k) code.push_back(current);
    }
    return code;
}

// Input points are in row-major order. Process one row in reverse column
// order so that the subsequence has strictly increasing coordinates.
inline vector<pair<int,int>> increasingChain(const vector<pair<int,int>>& hits) {
    vector<int> ends,origin,previous(hits.size(),-1);
    for (int first=0;first<int(hits.size());) {
        int last=first+1;
        while (last<int(hits.size()) && hits[last].first==hits[first].first) ++last;
        for (int k=last-1;k>=first;--k) {
            int v=hits[k].second;
            int dest=std::lower_bound(ends.begin(),ends.end(),v)-ends.begin();
            if (dest) previous[k]=origin[dest-1];
            if (dest==int(ends.size())) {ends.push_back(v);origin.push_back(k);}
            else {ends[dest]=v;origin[dest]=k;}
        }
        first=last;
    }
    vector<pair<int,int>> out;
    for (int p=origin.empty() ? -1 : origin.back();p>=0;p=previous[p]) out.push_back(hits[p]);
    std::reverse(out.begin(),out.end());
    return out;
}

inline vector<pair<int,int>> wordAnchors(const vector<int>& a,const vector<int>& b) {
    auto x=words(a,5),y=words(b,5);
    std::unordered_map<int,vector<int>> pos;
    for (int j=0;j<int(y.size());++j) {
        auto& bucket=pos[y[j]];
        if (bucket.size()<=10) bucket.push_back(j+3);
    }
    vector<pair<int,int>> hits;
    for (int i=0;i<int(x.size());++i) {
        auto f=pos.find(x[i]);
        if (f!=pos.end() && f->second.size()<=10)
            for (int j:f->second) hits.emplace_back(i+3,j);
    }
    return increasingChain(hits);
}

struct Band {
    int m,n;
    vector<int> low,high;
    vector<size_t> offset;
    Band(int m,int n, const vector<pair<int,int>>& anchors,int radius):
        m(m),n(n),low(m+1),high(m+1),offset(m+2) {
        vector<pair<int,int>> points{{0,0}};
        for (auto [i,j]:anchors) if (i>points.back().first && j>points.back().second && i<m && j<n)
            points.emplace_back(i,j);
        points.emplace_back(m,n);
        int section=0,previous=0;
        for (int i=0;i<=m;++i) {
            while (section+2<int(points.size()) && points[section+1].first<i) ++section;
            auto [x,y]=points[section];auto [u,v]=points[section+1];
            int mid=y+int((int64_t(i-x)*(v-y))/max(1,u-x));
            low[i]=max(0,min(previous,mid)-radius);
            high[i]=min(n,mid+radius);
            if (i==m) high[i]=n;
            offset[i+1]=offset[i]+size_t(high[i]-low[i]+1);
            previous=mid;
        }
    }
    size_t index(int i,int j) const {return offset[i]+j-low[i];}
    bool contains(int i,int j) const {return j>=low[i] && j<=high[i];}
};

template<class Match>
inline Path bandPath(const Band& band,const vector<float>& oa,const vector<float>& ob,
                     float open,float ext,float terminal,Match score) {
    int m=band.m,n=band.n;
    vector<uint8_t> trace(band.offset.back());
    vector<float> h(n+1,impossible),v(n+1,impossible);
    h[0]=0;
    for (int j=1;j<=band.high[0];++j) { h[j]=-(open+ext*j)*terminal;trace[j]=Right|(j>1?8:0); }
    for (int i=1;i<=m;++i) {
        int lo=band.low[i],hi=band.high[i],prevLo=band.low[i-1],prevHi=band.high[i-1];
        float diag=lo>0 && lo-1>=prevLo && lo-1<=prevHi ? h[lo-1] : impossible;
        float f=impossible,left=impossible;
        for (int j=lo;j<=hi;++j) {
            bool valid=j>=prevLo && j<=prevHi;
            float up=valid ? h[j] : impossible;
            size_t code=band.index(i,j);
            if (!j) {
                left=h[j]=-(open+ext*i)*terminal;
                trace[code]=Left|(i>1?4:0); diag=up;continue;
            }
            float gv=oa[i-1]*(j==n ? terminal : ob[j-1]);
            float gh=ob[j-1]*(i==m ? terminal : oa[i-1]);
            float vo=up-open*gv,fo=left-open*gh;
            float vertical=valid ? v[j] : impossible;
            uint8_t flags=(vertical>vo?4:0)|(f>fo?8:0);
            v[j]=max(vertical,vo)-ext*gv;f=max(f,fo)-ext*gh;
            float best=diag+score(i-1,j-1);int state=Both;
            if (v[j]>best) {best=v[j];state=Left;}
            if (f>best) {best=f;state=Right;}
            left=h[j]=best;trace[code]=flags|state;diag=up;
        }
    }
    Path path;
    int i=m,j=n,state=trace[band.index(m,n)]&3;
    while (i||j) {
        auto flags=trace[band.index(i,j)];
        path.push_back(Step(state));
        bool extend=false;
        if (state==Both) {--i;--j;}
        else if (state==Left) {--i;extend=flags&4;}
        else {--j;extend=flags&8;}
        if (!extend) state=trace[band.index(i,j)]&3;
    }
    std::reverse(path.begin(),path.end());
    return path;
}
