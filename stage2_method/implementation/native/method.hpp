#pragma once
#include "proposals.hpp"

namespace bex {
using namespace sr;
struct Choice {
    Hist gain;
    Row row;
    int other=-1;
    Row alt;
    bool found=false;
};
// One interval can leave every internal boundary unchanged or cheaper.
// Only whole rows reach feasible(), which checks both exposed boundaries.
template<class F> inline void intervals(Search& r,Job j,const Path& p,bool diagonal,F visit){
    auto& z=r.z;
    Row a=r.s.plan[j.d];
    if(a[j.t]==p)return;
    Row out=a;
    out.fill(p);visit(out);
    if(diagonal || z.T==1)return;
    out=a;out[j.t]=p;visit(out);
    if(z.T>2){
        if(j.t>0 && j.t<z.T-1){
            out=a;
            fill(out.begin(),out.begin()+j.t+1,p);visit(out);
            out=a;fill(out.begin()+j.t,out.begin()+z.T,p);visit(out);
        }
    }
}
inline void exchange(Search& r,Proposer& generate,Job key,int pass,bool diagonal,bool try_pair){
    auto& s=r.s;auto& z=r.z; int d=key.d;
    r.stats.first_searches++;
    auto pool=generate.make(key,pass);
    auto begin=ns();
    r.stats.responses++;
    r.stats.diagonal_calls+=diagonal;
    Choice best,block;
    int hot=key.t*z.m+key.e,blocked=-1;
    for(const auto& p:pool) intervals(r,key,p,diagonal,[&](const Row& row){
        array<int,H> c;
        if(!r.feasible(d,row,-1,nullptr,c))return;
        auto& dx=r.delta;dx.clear();dx.row(d,row);r.stats.moves++;
        if(!dx.test()){r.stats.filtered++;return;}
        if(dx.hist.improves()){
            if(!best.found || dx.hist<best.gain){
                best.found=true;best.gain=dx.hist;best.row=row;
            }
        }else if(!best.found && try_pair && dx.diff[hot]<0 && (!block.found || dx.hist<block.gain)){
            int i=-1; Int maxq=0;
            for(int a:dx.keys)if(dx.diff[a]>0){
                Int q=z.tick(a,s.load[a]+dx.diff[a]);
                if(q>maxq && q>s.q[a]){i=a;maxq=q;}
            }
            if(i>=0){block.found=true;block.gain=dx.hist;block.row=row;blocked=i;}
        }
    });
    r.stats.operator_ns+=ns()-begin;
    if(!best.found && block.found && r.coupled){
        r.stats.blocked++;
        auto second=ns();
        int t=blocked/z.m,e=blocked%z.m;
        vector<pair<Int,int>> others;
        for(int b=0;b<z.D;b++)if(b!=d && z.dem[b].h[t]){
            Int x=0;
            z.flow(t,s.plan[b][t],z.dem[b].h[t],[&](int a,Int y){if(a==e)x+=y;});
            if(x)others.emplace_back(-x,b);
        }
        sort(others.begin(),others.end());
        for(int k=0;k<min<int>(r.fanout,others.size()) && ns()<r.deadline;k++){
            int b=others[k].second;
            Job other{s.q[blocked],-others[k].first,b,t,e};
            // Conditional offers: the trial releases the old capacity of d
            // and consumes capacity on its replacement. No state is published.
            r.delta.clear();r.delta.row(d,block.row);
            auto base=r.stats.propose_ns;
            r.stats.second_searches++;
            auto alts=generate.make(other,pass,&r.delta.diff);
            r.stats.second_propose_ns+=r.stats.propose_ns-base;
            for(const auto& p:alts)intervals(r,other,p,diagonal,[&](const Row& row){
                r.stats.paired++;
                if(r.transaction(d,block.row,b,&row) && (!best.found || r.delta.hist<best.gain)){
                    best.found=true;best.gain=r.delta.hist;best.row=block.row;
                    best.other=b;best.alt=row;
                }
            });
        }
        if(best.found && !r.transaction(best.other,best.alt))r.stats.both_stuck++;
        r.stats.second_ns+=ns()-second;
    }
    if(best.found){
        check(r.transaction(d,best.row,best.other,best.other<0?nullptr:&best.alt,true),"BEX commit mismatch");
        check(best.gain.h==r.delta.hist.h,"BEX combined delta mismatch");
    }
}
inline void solve(Search& r){
    Proposer generate(r);
    for(int pass=0;pass<r.sweeps && ns()<r.deadline;pass++){
        bool diagonal=r.same || (pass<r.initial_passes && ns()<r.initial_end);
        r.diagonal_pass=diagonal;
        auto jobs=queue_jobs(r,pass);
        Int before=r.stats.accepted;int visited=0;
        r.stats.passes++;
        for(auto j:jobs){
            if(ns()>=r.deadline)break;
            if(diagonal && !r.same && ns()>=r.initial_end)break;
            Job key=focus(r,j.d);
            if(key.peak==0)continue;
            exchange(r,generate,key,pass,diagonal,pass>0 && visited<r.breadth && r.coupled);
            visited++;
        }
        if(r.cut)r.relock();
        if(!pass)r.stats.initial_ns=ns()-r.start;
        if(before==r.stats.accepted && pass>0 && (pass+1)*r.breadth>=r.z.n &&
           (!diagonal || r.same))break;
    }
}
} // namespace bex
