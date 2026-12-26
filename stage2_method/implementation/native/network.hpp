#pragma once
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sr {
using namespace std;
using Int = int64_t;
using Wide = __int128_t;
using Clock = chrono::steady_clock;
inline Int ns() {return chrono::duration_cast<chrono::nanoseconds>(Clock::now().time_since_epoch()).count();}
inline void check(bool b, const char* msg) { if (!b) throw runtime_error(msg); }
inline Int combine(Int a, Int b) {
    if (a == b || b == 1) return a;
    Wide v = Wide(a/gcd(a,b))*b;
    check(v < (Wide(1)<<62),"ECMP common denominator too large");
    return Int(v);
}
constexpr int H = 12;
constexpr int MAX_SEG = 8;
struct Path {
    int k = 0;
    array<int,MAX_SEG+1> node{};
    int operator[](int i) const {return node[i];}
    int& operator[](int i) {return node[i];}
    bool operator==(const Path& p) const {
        return k==p.k && equal(node.begin(), node.begin()+k+1, p.node.begin());
    }
};
using Row = array<Path,H>;
inline int dist(const Path& p,const Path& q){
    if(p==q) return 0;
    int c=p.k+q.k;
    for(int i=0;i<p.k;i++) for(int j=0;j<q.k;j++)
        if(p[i]==q[j] && p[i+1]==q[j+1]) c-=2;
    return c;
}
struct Arc {int u, v; Int w; Wide cap_num, cap_den;};
struct Demand {int s,b; array<Int,H> h{}; Path direct()const{return {1,{s,b}};}};
struct Period {
    vector<int> next, order; // [target * n + source], then order by increasing distance
    vector<char> down;
    Int unit = 1;
};
struct Network {
    int n,m,D,T,K,N;
    vector<Arc> arc;
    vector<Demand> dem;
    vector<vector<int>> adj,rev;
    vector<int> multi;
    vector<Period> g;
    array<int,H> limit{};
    vector<Wide> den,num;
    vector<Int> floor,lower;
    vector<int> by_floor;
    Int repeats=0, targets=0;
    // All data supplied by the frozen Python Instance, no filesystem interface.
    explicit Network(const Int* p) {
        n=*p++; m=*p++; D=*p++; T=*p++; K=*p++; N=T*m;
        check(n>=1 && n<=2000 && m<=20000 && D<=50000 && T>0 && T<=H && K>=2 && K<=MAX_SEG,"native envelope");
        adj.resize(n); rev.resize(n);
        for(int i=0;i<m;i++){
            int u=*p++,v=*p++; Int w=*p++;
            Wide low=*p++,high=*p++,denom=*p++;
            arc.push_back({u,v,w,low+(high<<60),denom});
            adj[u].push_back(i); rev[v].push_back(i);
        }
        for(auto& a:adj) sort(a.begin(),a.end(),[&](int i,int j){return arc[i].v<arc[j].v;});
        g.resize(T);
        for(auto& a:g){
            a.down.assign(m,0); int count=*p++;
            for(int i=0;i<count;i++) a.down[*p++]=1;
        }
        for(int t=1;t<T;t++) limit[t]=*p++;
        dem.resize(D);
        for(auto& d:dem){
            d.s=*p++; d.b=*p++;
            for(int t=0;t<T;t++) d.h[t]=*p++;
        }
        floor.assign(N,0); lower.assign(N,0);
    }
    inline bool reachable(int t,int u,int v)const{return g[t].next[v*n+u]!=-2;}
    inline bool legal(int d,int t,const Path& p)const{
        if(p.k<1 || p.k>K || p[0]!=dem[d].s || p[p.k]!=dem[d].b) return false;
        for(int i=0;i<p.k;i++){
            if(p[i]==p[i+1] || p[i+1]<0 || p[i+1]>=n || !reachable(t,p[i],p[i+1])) return false;
            for(int j=0;j<i;j++) if(p[j]==p[i] && p[j+1]==p[i+1]) return false;
        }
        return true;
    }
    template<class F> inline void each(int a,F fun)const{
        if(a>=0) {fun(a);return;}
        if(a<=-3){int j=-a-3, end=j+multi[j]; while(j<end)fun(multi[++j]);}
    }
    inline int degree(int a)const{return a>=0?1:(a<=-3?multi[-a-3]:0);}
    template<class F> void forward(const int* dest,int u,int v,Int mass,F& f)const{
        while(u!=v){
            int a=dest[u];
            if(a>=0){f(a,mass); u=arc[a].v;continue;}
            check(a<=-3,"unreachable node segment");
            int j=-a-3, k=multi[j++];
            check(mass%k==0,"noninteger split");
            for(int i=0;i<k;i++){
                int e=multi[j+i]; f(e,mass/k); forward(dest,arc[e].v,v,mass/k,f);
            }
            return;
        }
    }
    template<class F> inline void flow(int t,const Path& p,Int amount,F f)const{
        if(!amount)return;
        for(int i=1;i<=p.k;i++)
            forward(&g[t].next[p[i]*n],p[i-1],p[i],amount*g[t].unit,f);
    }
    // Removing edges cannot create a shorter path. If a destination's entire
    // nominal DAG is still live, its distances and *all* tight choices persist.
    template<class W> void build(){
        vector<W> ds(n);
        vector<Int> mult(n), perTarget(n,1);
        vector<int> ties;
        using Item=pair<W,int>;
        vector<Item> heap;
        vector<vector<int>> broken(T);
        for(int t=0;t<T;t++) for(int i=0;i<m;i++) if(g[t].down[i]) broken[t].push_back(i);
        for(int t=0;t<T;t++){
            auto& z=g[t]; z.next.resize(n*n); z.order.resize(n*n);
            for(int b=0;b<n;b++){
                auto nxt=z.next.data()+b*n; auto ord=z.order.data()+b*n;
                bool reuse=t>0;
                for(int e:broken[t]){
                    int a=g[0].next[b*n+arc[e].u];
                    if(a==e) {reuse=false;break;}
                    if(a<=-3)each(a,[&](int k){if(k==e)reuse=false;});
                    if(!reuse)break;
                }
                if(reuse){
                    copy_n(&g[0].next[b*n],n,nxt);copy_n(&g[0].order[b*n],n,ord);
                    z.unit=combine(z.unit,perTarget[b]); repeats++; continue;
                }
                targets++;
                W inf=numeric_limits<W>::max();
                fill(ds.begin(),ds.end(),inf); ds[b]=0;
                heap.clear(); heap.emplace_back(0,b); int count=0;
                while(!heap.empty()){
                    pop_heap(heap.begin(),heap.end(),greater<Item>());
                    auto [len,u]=heap.back(); heap.pop_back();
                    if(ds[u]!=len)continue;
                    ord[count++]=u;
                    for(int e:rev[u]) if(!z.down[e]){
                        int v=arc[e].u;
                        W l=len+arc[e].w;
                        if(l<ds[v]){
                            ds[v]=l; heap.emplace_back(l,v);
                            push_heap(heap.begin(),heap.end(),greater<Item>());
                        }
                    }
                }
                for(int u=0;u<n;u++) if(ds[u]==inf){nxt[u]=-2;ord[count++]=u;}
                check(count==n,"Dijkstra size");
                nxt[b]=-1; mult[b]=1;
                Int overall=1;
                for(int j=1;j<n;j++){
                    int u=ord[j]; if(ds[u]==inf)break;
                    ties.clear(); Int downstream=1;
                    for(int e:adj[u]) if(!z.down[e]){
                        int v=arc[e].v;
                        if(ds[v]!=inf && ds[u]==ds[v]+arc[e].w){
                            ties.push_back(e); downstream=combine(downstream,mult[v]);
                        }
                    }
                    check(!ties.empty(),"empty tight set");
                    if(ties.size()==1)nxt[u]=ties[0];
                    else{
                        nxt[u]=-int(multi.size())-3; multi.push_back(ties.size());
                        multi.insert(multi.end(),ties.begin(),ties.end());
                    }
                    check(Wide(downstream)*ties.size() < (Wide(1)<<62),"split product");
                    mult[u]=downstream*ties.size(); overall=combine(overall,mult[u]);
                }
                if(!t)perTarget[b]=overall;
                z.unit=combine(z.unit,overall);
            }
        }
    }
    void init(){
        Wide maxw=0;
        for(const auto& a:arc)maxw=max(maxw,Wide(a.w));
        if(n*maxw<numeric_limits<Int>::max())build<Int>(); else build<Wide>();
        den.resize(N); num.resize(N);
        for(int t=0;t<T;t++){
            Wide sum=0;
            for(const auto& d:dem){
                check(reachable(t,d.s,d.b),"infeasible: unreachable demand");
                sum+=d.h[t];
            }
            Int s=g[t].unit;
            check(sum*K < (Wide(1)<<61)/s,"flow exceeds native envelope");
            for(int e=0;e<m;e++){
                auto a=arc[e]; int i=t*m+e;
                check(a.cap_num<(Wide(1)<<125)/s,"denominator overflow");
                den[i]=a.cap_num*s; num[i]=a.cap_den*1000000;
                check(sum*s*K<(Wide(1)<<125)/num[i],"tick numerator overflow");
                check(sum*s*K*num[i]/den[i]<(Wide(1)<<61),"tick exceeds envelope");
            }
        }
    }
    inline Int tick(int i,Int flow)const{
        Wide x=Wide(flow)*num[i], y=den[i];
        if((x|y)<=numeric_limits<Int>::max()){
            Int p=Int(x)/Int(y), r=Int(x)%Int(y);
            return p+(r>Int(y)-r || (r==Int(y)-r && (p&1)));
        }
        Int p=x/y; Wide r=x%y;
        return p+(2*r>y || (2*r==y && (p&1)));
    }
    // P4. An actual tight edge e is a possible DAG step for its own head.
    // For both reachable sets exclude e. Stop early on finding an escape.
    void certify(){
        vector<vector<int>> out(n),in(n);
        vector<int> q(n),r(n),s(n);
        for(int t=0;t<T;t++){
            for(int u=0;u<n;u++){out[u].clear();in[u].clear();}
            vector<int> active;
            for(int e=0;e<m;e++){
                const auto& a=arc[e];
                each(g[t].next[a.v*n+a.u],[&](int i){
                    if(i==e){out[a.u].push_back(e); in[a.v].push_back(e);active.push_back(e);}
                });
            }
            for(int e:active){
                auto& a=arc[e]; int id=t*m+e+1;
                int l=0,h=1; q[0]=a.u; r[a.u]=id;
                while(l<h && r[a.v]!=id){
                    int u=q[l++];
                    for(int i:out[u])if(i!=e && r[arc[i].v]!=id){
                        r[arc[i].v]=id; q[h++]=arc[i].v;
                    }
                }
                if(r[a.v]==id)continue;
                q[0]=a.v; s[a.v]=id; l=0;h=1;
                while(l<h){
                    int v=q[l++];
                    for(int i:in[v])if(i!=e && s[arc[i].u]!=id){
                        s[arc[i].u]=id; q[h++]=arc[i].u;
                    }
                }
                Int x=0;
                for(const auto& d:dem)
                    if((r[d.s]==id && r[d.b]!=id)||(s[d.s]!=id && s[d.b]==id)) x+=d.h[t];
                lower[id-1]=x*g[t].unit;
                floor[id-1]=tick(id-1,lower[id-1]);
            }
        }
        by_floor.resize(N);iota(by_floor.begin(),by_floor.end(),0);
        stable_sort(by_floor.begin(),by_floor.end(),[&](int i,int j){return floor[i]>floor[j];});
    }
    int prefix(const vector<Int>& q,vector<char>& fixed)const{
        fixed.assign(N,0);
        if(by_floor.empty())return 0;
        vector<Int> b(q); sort(b.begin(),b.end(),greater<Int>());
        int r=0;
        for(int i:by_floor){
            if(b[r]!=floor[i])break;
            check(q[i]==floor[i],"invalid P6 witness");
            fixed[i]=1;r++;
        }
        return r;
    }
};
} // namespace sr
