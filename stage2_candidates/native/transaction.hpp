#pragma once
#include "network.hpp"

namespace sr {
// Descending, signed changes in multiplicity. Missing key means zero.
struct Hist {
    vector<pair<Int,int>> h;
    inline bool improves()const{return !h.empty() && h.front().second<0;}
    inline bool operator<(const Hist& b)const{
        size_t i=0,j=0;
        while(i<h.size() && j<b.h.size()){
            if(h[i].first>b.h[j].first)return h[i].second<0;
            if(h[i].first<b.h[j].first)return b.h[j].second>0;
            if(h[i].second!=b.h[j].second)return h[i].second<b.h[j].second;
            i++;j++;
        }
        return i<h.size()?h[i].second<0:(j<b.h.size() && b.h[j].second>0);
    }
    inline void shift(Int old,Int cur){
        if(old!=cur){h.emplace_back(old,-1); h.emplace_back(cur,1);}
    }
    void pack(){
        sort(h.begin(),h.end(),[](const auto& a,const auto& b){return a.first>b.first;});
        int k=0;
        for(auto [v,c]:h){
            if(k && h[k-1].first==v){
                h[k-1].second+=c;
                if(!h[k-1].second)k--;
            }else h[k++]={v,c};
        }
        h.resize(k);
    }
    void sum(const Hist& a,const Hist& b){
        h.clear(); size_t i=0,j=0;
        while(i<a.h.size() || j<b.h.size()){
            if(j==b.h.size() || (i<a.h.size() && a.h[i].first>b.h[j].first)) h.push_back(a.h[i++]);
            else if(i==a.h.size() || b.h[j].first>a.h[i].first) h.push_back(b.h[j++]);
            else{
                int c=a.h[i].second+b.h[j].second;
                if(c)h.emplace_back(a.h[i].first,c);
                i++;j++;
            }
        }
    }
};
struct State {
    Network& z;
    vector<Row> plan;
    vector<Int> load, q;
    vector<char> fixed;
    int pins=0;
    array<int,H> used{};
    explicit State(Network& a):z(a),plan(a.D),load(a.N),q(a.N),fixed(a.N){
        for(int d=0;d<z.D;d++)plan[d].fill(z.dem[d].direct());
        rebuild();
    }
    int zero=0,perm=0;
    void rebuild(){
        zero=perm=0; used.fill(0); fill(load.begin(),load.end(),0);
        for(int d=0;d<z.D;d++){
            const auto& dem=z.dem[d];
            for(int t=0;t<z.T;t++){
                const auto& p=plan[d][t];
                check(z.legal(d,t,p),"illegal table");
                z.flow(t,p,dem.h[t],[&](int e,Int x){load[t*z.m+e]+=x;});
                if(t){
                    int c=dist(plan[d][t-1],p); used[t]+=c;
                    check(used[t]<=z.limit[t],"boundary overrun");
                    if(c && !dem.h[t]){
                        zero+=c;
                        if(all_of(dem.h.begin(),dem.h.end(),[](Int x){return !x;}))perm+=c;
                    }
                }
            }
        }
        for(int i=0;i<z.N;i++){
            check(load[i]>=z.lower[i],"P4 violation");
            q[i]=z.tick(i,load[i]);
        }
    }
    void audit(bool enforceZ){
        auto a=load, b=q; auto c=used;
        rebuild();
        check(a==load && b==q && c==used,"delta drift");
        check(!enforceZ || zero==0,"zero-volume edit");
    }
    void lock(){pins=z.prefix(q,fixed);}
};
struct Delta {
    State& s;
    Network& z;
    vector<Int> diff;
    vector<int> keys;
    vector<char> seen;
    Hist hist;
    explicit Delta(State& a):s(a),z(a.z),diff(z.N),seen(z.N){}
    inline void clear(){
        for(int i:keys){diff[i]=0;seen[i]=0;}
        keys.clear(); hist.h.clear();
    }
    inline void add(int i,Int x){
        if(!seen[i]){keys.push_back(i);seen[i]=1;}
        diff[i]+=x;
    }
    inline void change(int d,int t,const Path& p){
        auto& old=s.plan[d][t]; Int h=z.dem[d].h[t];
        if(!h || old==p)return;
        auto push=[&](int a,Int x){add(t*z.m+a,x);};
        z.flow(t,old,-h,push);z.flow(t,p,h,push);
    }
    void row(int d,const Row& r){
        for(int t=0;t<z.T;t++)change(d,t,r[t]);
    }
    bool test(){
        hist.h.clear();
        for(int i:keys)if(diff[i]){
            Int x=s.load[i]+diff[i];
            check(x>=z.lower[i],"bad delta");
            Int y=z.tick(i,x);
            if(s.fixed[i] && y!=z.floor[i])return false;
            hist.shift(s.q[i],y);
        }
        hist.pack();
        return true;
    }
    void apply(){
        for(int i:keys)if(diff[i]){
            s.load[i]+=diff[i]; s.q[i]=z.tick(i,s.load[i]);
        }
    }
};
struct Event {Int dt, kind, d, other, peak, top_changed, edits, pins, first_rank, new_tick, phase;};
struct Stats {
    Int offers=0,moves=0,diagonal_accepts=0,responses=0,accepted=0,changing=0,joint=0,blocked=0,
        paired=0,both_stuck=0,propose_ns=0,operator_ns=0,second_ns=0,passes=0,
        exact_checks=0,second_propose_ns=0,diagonal_calls=0,initial_ns=0,locks_ns=0,filtered=0;
};
struct Search {
    State& s; Network& z;
    Delta delta;
    Int start,deadline,initial_end;
    bool same, cut, coupled, audit, guard, grid, residual, interval;
    int width,fanout,sweeps,breadth,seed,initial_passes;
    Stats stats;
    bool diagonal_pass=false;
    vector<Event> trace;
    explicit Search(State& a,const Int* p):s(a),z(a.z),delta(a){
        start=ns();deadline=start+p[0]; same=p[1];cut=p[2];coupled=p[3];audit=p[4];
        width=p[5];fanout=p[6];sweeps=p[7];breadth=p[8];seed=p[9];guard=p[10];
        initial_end=start+(p[0]/1000)*p[11];
        grid=p[12]==1;residual=p[12]==2;interval=p[12]==3;initial_passes=p[13];
        check(width>0 && sweeps>0 && breadth>0 && fanout>0,"invalid search settings");
        if(cut)relock();
        record(0,-1,-1,0);
    }
    void relock(){
        auto begin=ns();s.lock();stats.locks_ns+=ns()-begin;
    }
    void record(int k,int d,int b,Int v){
        Int peak=0,rank=0,next=0;
        // v is the largest changed tick. Its count strictly decreased.
        // The first divergence follows the last surviving copy of v or above.
        for(Int y:s.q){
            peak=max(peak,y);
            rank+=Int(y>=v);
            next=max(next,y<v?y:0);
        }
        trace.push_back({ns()-start,k,d,b,peak,v,accumulate(s.used.begin(),s.used.end(),0),
                         s.pins,k?rank+1:0,next,diagonal_pass?1:0});
    }
    bool validRow(int d,const Row& r,array<int,H>& c)const{
        for(int t=0;t<z.T;t++){
            if(!z.legal(d,t,r[t]))return false;
            if(t){
                int k=dist(r[t-1],r[t]);
                if(k && ((guard && !z.dem[d].h[t])||same))return false;
                c[t]+=k-dist(s.plan[d][t-1],s.plan[d][t]);
            }
        }
        return true;
    }
    bool feasible(int d,const Row& r,int b,const Row* o,array<int,H>& c)const{
        c=s.used;
        if(!validRow(d,r,c))return false;
        if(o && (b==d || !validRow(b,*o,c)))return false;
        for(int t=1;t<z.T;t++)if(c[t]>z.limit[t])return false;
        return true;
    }
    bool transaction(int d,const Row& r,int b=-1,const Row* o=nullptr,bool publish=false){
        stats.moves++;
        array<int,H> c;
        if(!feasible(d,r,b,o,c))return false;
        delta.clear();delta.row(d,r);
        if(o)delta.row(b,*o);
        if(!delta.test() || !delta.hist.improves())return false;
        if(!publish)return true;
        Int top=delta.hist.h.front().first;
        delta.apply();s.used=c;s.plan[d]=r;
        if(o){s.plan[b]=*o;stats.joint++;}
        stats.accepted++;
        stats.diagonal_accepts+=diagonal_pass;
        for(int t=1;t<z.T;t++) if(dist(r[t-1],r[t]) || (o && dist((*o)[t-1],(*o)[t]))){
            stats.changing++;break;
        }
        if(audit){s.audit(guard);stats.exact_checks++;}
        record(o?2:1,d,b,top);return true;
    }
};
} // namespace sr
