#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <omp.h>

using std::array;
using std::max;
using std::min;
using std::pair;
using std::string;
using std::vector;

constexpr char alphabet[] = "ARNDCQEGHILKMFPSTWYV";
constexpr int types = 21;
constexpr float impossible = -1e30f;
using Column = array<float, types>;

// Standard BLOSUM62 half-bit scores, in the order given by alphabet.
constexpr int blosum[20][20] = {
{4,-1,-2,-2,0,-1,-1,0,-2,-1,-1,-1,-1,-2,-1,1,0,-3,-2,0},
{-1,5,0,-2,-3,1,0,-2,0,-3,-2,2,-1,-3,-2,-1,-1,-3,-2,-3},
{-2,0,6,1,-3,0,0,0,1,-3,-3,0,-2,-3,-2,1,0,-4,-2,-3},
{-2,-2,1,6,-3,0,2,-1,-1,-3,-4,-1,-3,-3,-1,0,-1,-4,-3,-3},
{0,-3,-3,-3,9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1},
{-1,1,0,0,-3,5,2,-2,0,-3,-2,1,0,-3,-1,0,-1,-2,-1,-2},
{-1,0,0,2,-4,2,5,-2,0,-3,-3,1,-2,-3,-1,0,-1,-3,-2,-2},
{0,-2,0,-1,-3,-2,-2,6,-2,-4,-4,-2,-3,-3,-2,0,-2,-2,-3,-3},
{-2,0,1,-1,-3,0,0,-2,8,-3,-3,-1,-2,-1,-2,-1,-2,-2,2,-3},
{-1,-3,-3,-3,-1,-3,-3,-4,-3,4,2,-3,1,0,-3,-2,-1,-3,-1,3},
{-1,-2,-3,-4,-1,-2,-3,-4,-3,2,4,-2,2,0,-3,-2,-1,-2,-1,1},
{-1,2,0,-1,-3,1,1,-2,-1,-3,-2,5,-1,-3,-1,0,-1,-3,-2,-2},
{-1,-1,-2,-3,-1,0,-2,-3,-2,1,2,-1,5,0,-2,-1,-1,-1,-1,1},
{-2,-3,-3,-3,-2,-3,-3,-3,-1,0,0,-3,0,6,-4,-2,-2,1,3,-1},
{-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4,7,-1,-1,-4,-3,-2},
{1,-1,1,0,-1,0,0,0,-1,-2,-2,0,-1,-2,-1,4,1,-3,-2,-2},
{0,-1,0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1,1,5,-2,-2,0},
{-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1,1,-4,-3,-2,11,2,-3},
{-2,-2,-2,-3,-2,-1,-2,-3,2,-1,-1,-2,-1,3,-3,-2,-2,2,7,-1},
{0,-3,-3,-3,-1,-2,-2,-3,-3,3,1,-2,1,-1,-2,-2,0,-3,-1,4}};

struct Sequence {
    string name, residues;
    vector<int> aa;
};

inline vector<Sequence> readFasta(const char *path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open input");
    vector<Sequence> seqs;
    string line;
    while (std::getline(in,line)) {
        if (!line.empty() && line.back()=='\r') line.pop_back();
        if (line.empty()) continue;
        if (line[0]=='>') {
            seqs.emplace_back();
            seqs.back().name=line.substr(1);
        } else {
            for (unsigned char c:line) {
                if (std::isspace(c) || std::string_view("-~.+#").find(c)!=string::npos) continue;
                if (seqs.empty()) throw std::runtime_error("expected FASTA header");
                char a=char(std::toupper(c));
                seqs.back().residues+=a;
                if (a=='U') a='C';
                if (a=='O') a='K';
                if (a=='B') a='D';
                if (a=='Z') a='E';
                if (a=='J') a='L';
                size_t index=std::string_view(alphabet).find(a);
                seqs.back().aa.push_back(index==string::npos ? 20 : int(index));
            }
        }
    }
    if (seqs.empty()) throw std::runtime_error("no FASTA records");
    return seqs;
}

struct Alignment {
    vector<int> ids;
    vector<vector<int>> positions;
    int width() const { return positions.empty() ? 0 : int(positions[0].size()); }
};

inline Alignment leaf(int id, int length) {
    Alignment a{{id},{vector<int>(length)}};
    std::iota(a.positions[0].begin(),a.positions[0].end(),0);
    return a;
}

enum Step : uint8_t { Both, Left, Right };
using Path=vector<Step>;

inline Alignment combine(const Alignment &a,const Alignment &b,const Path &path) {
    Alignment out;
    auto append=[&](const Alignment &p,Step gap) {
        for (size_t k=0;k<p.ids.size();++k) {
            out.ids.push_back(p.ids[k]);
            out.positions.emplace_back(path.size());
            auto &row=out.positions.back();
            int src=0;
            for (size_t col=0;col<path.size();++col)
                row[col]=path[col]==gap ? -1 : p.positions[k][src++];
        }
    };
    append(a,Right);
    append(b,Left);
    return out;
}

inline void writeFasta(const char *path,const vector<Sequence> &seqs,const Alignment &a) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot open output");
    for (size_t k=0;k<a.ids.size();++k) {
        const auto &s=seqs[a.ids[k]];
        out<<'>'<<s.name<<'\n';
        string line;
        line.reserve(a.width());
        for (int x:a.positions[k]) line+=x<0 ? '-' : s.residues[x];
        out<<line<<'\n';
    }
    if (!out) throw std::runtime_error("error writing output");
}

struct Guide {
    int n=0;
    vector<pair<int,int>> children;
};

inline Guide guideTree(vector<vector<float>> d) {
    int n=int(d.size());
    vector<int> id(n),size(n,1);
    std::iota(id.begin(),id.end(),0);
    Guide tree{n,{}};
    for (int k=n;k<2*n-1;++k) {
        float best=std::numeric_limits<float>::infinity();
        int a=-1,b=-1;
        for (int i=0;i<n;++i) if (size[i])
            for (int j=i+1;j<n;++j) if (size[j] && d[i][j]<best) {
                best=d[i][j]; a=i; b=j;
            }
        tree.children.emplace_back(id[a],id[b]);
        for (int i=0;i<n;++i) if (size[i] && i!=a && i!=b) {
            float avg=(size[a]*d[i][a]+size[b]*d[i][b])/(size[a]+size[b]);
            d[i][a]=d[a][i]=0.18f*min(d[i][a],d[i][b])+0.82f*avg;
        }
        size[a]+=size[b]; size[b]=0; id[a]=k;
    }
    return tree;
}

// Three-state affine DP. The low two bits name the best state, and
// bits 2 and 3 distinguish extension from opening during traceback.
inline Path affinePath(const vector<float> &score,int m,int n,
                       const vector<float>& wa,const vector<float>& wb,
                       float open,float extend,float terminal) {
    size_t stride=size_t(n)+1;
    vector<uint8_t> trace((size_t(m)+1)*stride);
    vector<float> h(stride),v(stride,impossible);
    for (int j=1;j<=n;++j) {
        h[j]=-(open+extend*j)*terminal; trace[j]=Right|(j>1 ? 8 : 0);
    }
    for (int i=1;i<=m;++i) {
        float diag=h[0],f=impossible;
        h[0]=-(open+extend*i)*terminal;
        trace[i*stride]=Left|(i>1 ? 4 : 0);
        const float *row=score.data()+size_t(i-1)*n;
        uint8_t *t=trace.data()+i*stride;
        for (int j=1;j<=n;++j) {
            float up=h[j];
            float gv=wa[i-1]*(j==n ? terminal : wb[j-1]);
            float gf=wb[j-1]*(i==m ? terminal : wa[i-1]);
            float vo=up-open*gv,fo=h[j-1]-open*gf;
            uint8_t flags=(v[j]>vo ? 4 : 0)|(f>fo ? 8 : 0);
            v[j]=max(v[j],vo)-extend*gv;
            f=max(f,fo)-extend*gf;
            float value=diag+row[j-1]; uint8_t state=Both;
            if (v[j]>value) { value=v[j]; state=Left; }
            if (f>value) { value=f; state=Right; }
            h[j]=value; t[j]=flags|state;
            diag=up;
        }
    }
    Path path;
    int i=m,j=n,state=trace[i*stride+j]&3;
    while (i||j) {
        uint8_t flags=trace[i*stride+j];
        path.push_back(Step(state));
        bool extending=false;
        if (state==Both) { --i; --j; }
        else if (state==Left) { --i; extending=flags&4; }
        else { --j; extending=flags&8; }
        if (!extending) state=trace[i*stride+j]&3;
    }
    std::reverse(path.begin(),path.end());
    return path;
}
