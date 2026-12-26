// One live instance per worker. No input paths, references or cross-cell state.
#include "transaction.hpp"
#include <memory>
#ifdef SEARCH
#include "../TDP/method.hpp"
#include "../BEX/method.hpp"
#endif
#define API extern "C" __declspec(dllexport)
using namespace sr;
static unique_ptr<Network> z;
static unique_ptr<State> st;
static unique_ptr<Search> run;
static string err;
template<class F> int checked(F f){
    try{err.clear(); f(); return 0;}catch(const exception& e){err=e.what();return -1;}
}
API const char* message(){return err.c_str();}
API int make_net(const Int* packet,Int* units){
    return checked([&](){
        run.reset(); st.reset(); z.reset();
        z=make_unique<Network>(packet); z->init();
        for(int t=0;t<z->T;t++)units[t]=z->g[t].unit;
        units[z->T]=z->repeats; units[z->T+1]=z->targets;
        st=make_unique<State>(*z);
    });
}
API int floors(Int* raw,Int* ticks){
    return checked([&](){
        z->certify();
        if(raw)copy(z->lower.begin(),z->lower.end(),raw);
        if(ticks)copy(z->floor.begin(),z->floor.end(),ticks);
    });
}
API void copy_state(Int* raw,Int* ticks,Int* info){
    if(raw)copy(st->load.begin(),st->load.end(),raw);
    if(ticks)copy(st->q.begin(),st->q.end(),ticks);
    if(info){
        for(int t=0;t<z->T;t++) info[t]=st->used[t];
        info[z->T]=st->zero;info[z->T+1]=st->perm;
    }
}
API int update_state(const int* sparse,int count){
    return checked([&](){
        auto candidate=make_unique<State>(*z);
        for(int j=0;j<count;j++){
            int d=*sparse++,t=*sparse++,k=*sparse++;
            check(d>=0 && d<z->D && t>=0 && t<z->T && k>=1 && k<=z->K,"path index/length");
            auto& p=candidate->plan[d][t]; p.k=k;
            for(int i=0;i<=k;i++)p[i]=*sparse++;
        }
        if(count)candidate->rebuild();
        run.reset();st=std::move(candidate);
    });
}
API int snapshot(int* sparse){
    int count=0;
    for(int d=0;d<z->D;d++)for(int t=0;t<z->T;t++){
        auto& p=st->plan[d][t];
        if(p.k==1)continue;
        count++;
        *sparse++=d;*sparse++=t;*sparse++=p.k;
        for(int j=0;j<=p.k;j++)*sparse++=p[j];
    }
    return count;
}
API int lock_state(char* mask){
    st->lock(); if(mask)copy(st->fixed.begin(),st->fixed.end(),mask); return st->pins;
}
API void graph(int t,signed char* reach,int* nxt){
    auto& a=z->g[t].next;int n=z->n;
    for(int u=0;u<n;u++)for(int v=0;v<n;v++){
        int e=a[v*n+u];
        reach[u*n+v]=e!=-2;
        if(nxt)nxt[u*n+v]=e>=0?e:(e<=-3?z->multi[-e-2]:-1);
    }
}
// Doubles are output only for generating LP and local-search proposals.
API void price(int t,const double* cost,double* out){
    auto& p=z->g[t];int n=z->n;
    vector<double> x(n);
    for(int v=0;v<n;v++){
        x[v]=0;
        for(int k=1;k<n;k++){
            int u=p.order[v*n+k], a=p.next[v*n+u];
            if(a>=0)x[u]=cost[a]+x[z->arc[a].v];
            else if(a==-2)x[u]=numeric_limits<double>::infinity();
            else{
                double y=0;
                z->each(a,[&](int i){y+=cost[i]+x[z->arc[i].v];});
                x[u]=y/z->degree(a);
            }
        }
        for(int u=0;u<n;u++)out[u*n+v]=x[u];
    }
}
API int segment(int t,int u,int v,int* ids,double* weights){
    if(!z->reachable(t,u,v))return 0;
    int k=0; Int unit=z->g[t].unit;
    static vector<Int> amounts;
    if(int(amounts.size())!=z->m) amounts.assign(z->m,0);
    auto push=[&](int i,Int x){
        if(!amounts[i])ids[k++]=i;
        amounts[i]+=x;
    };
    z->forward(&z->g[t].next[v*z->n],u,v,unit,push);
    for(int j=0;j<k;j++){weights[j]=double(amounts[ids[j]])/unit;amounts[ids[j]]=0;}
    return k;
}
API int improve(int d,int a,int b,int k,const int* nodes,int guard,int commit){
    int r=0;
    int code=checked([&](){
        check(a>=0 && a<=b && b<z->T && d>=0 && d<z->D && k>0 && k<=z->K,"bad move");
        if(!run){
            Int p[14]={0,0,0,1,0,1,1,1,1,0,guard,0};
            run=make_unique<Search>(*st,p);
        }
        run->guard=guard;
        Row row=st->plan[d]; Path path{k};
        copy_n(nodes,k+1,path.node.begin());
        for(int t=a;t<=b;t++)row[t]=path;
        r=run->transaction(d,row,-1,nullptr,commit);
    });
    return code<0?code:r;
}
#ifdef SEARCH
// Small-case test adapter: submit a finite pool without running the proposer.
API int pool_response(int d,const int* a,int count,int diagonal,int guard){
    return checked([&](){
        vector<Path> pool;
        for(int k=0;k<count;k++){
            Path p; p.k=*a++;
            check(p.k>0 && p.k<=z->K,"bad pool length");
            for(int j=0;j<=p.k;j++)p[j]=*a++;
            pool.push_back(p);
        }
        Int settings[14]={0,diagonal,0,1,1,1,1,1,1,0,guard,0};
        run=make_unique<Search>(*st,settings);
        tdp::respond(*run,d,pool,diagonal);
    });
}
API int try_pair(int d,int b,const int* a,int guard,int publish){
    int r=0;
    int code=checked([&](){
        check(d>=0 && b>=0 && d<z->D && b<z->D && d!=b,"bad pair");
        Row p{},q{};
        for(Row* row:{&p,&q})for(int t=0;t<z->T;t++){
            Path& v=(*row)[t];
            v.k=*a++;
            check(v.k>0 && v.k<=z->K,"bad pair length");
            for(int j=0;j<=v.k;j++)v[j]=*a++;
        }
        Int settings[14]={0,0,0,1,1,1,1,1,1,0,guard,0};
        run=make_unique<Search>(*st,settings);
        r=run->transaction(d,p,b,&q,publish);
    });
    return code<0?code:r;
}
API int optimize(int method,const Int* settings,Int* stats){
    return checked([&](){
        run=make_unique<Search>(*st,settings);
        if(method==1)tdp::solve(*run);
        else if(method==2)bex::solve(*run);
        else check(false,"unknown method");
        if(run->cut)run->relock();
        st->audit(run->guard);
        static_assert(sizeof(Stats)==20*sizeof(Int));
        memcpy(stats,&run->stats,sizeof(Stats));
        stats[20]=run->trace.size();
    });
}
API void progress(Int* dst){
    static_assert(sizeof(Event)==11*sizeof(Int));
    memcpy(dst,run->trace.data(),run->trace.size()*sizeof(Event));
}
#include "../baselines/ports.hpp"
#endif
