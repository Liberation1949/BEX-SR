#pragma once
#include "transaction.hpp"

namespace sr {
// Scheduling is heuristic. A touched coordinate at its individual lower
// bound is never selected for relief, but can still carry other traffic.
struct Job {
    Int peak=0, amount=0; int d=0,t=0,e=-1;
    bool operator<(const Job& a)const{
        if(peak!=a.peak)return peak>a.peak;
        if(amount!=a.amount)return amount>a.amount;
        return d<a.d;
    }
};
inline Job focus(const Search& r,int d){
    auto& z=r.z; auto& s=r.s;
    Job key{};key.d=d;
    for(int t=0;t<z.T;t++){
        auto& p=s.plan[d][t];
        z.flow(t,p,z.dem[d].h[t],[&](int e,Int x){
            int i=t*z.m+e;
            if(s.fixed[i] || s.q[i]<=z.floor[i] || s.q[i]<key.peak)return;
            if(s.q[i]>key.peak || x>key.amount)key={s.q[i],x,d,t,e};
        });
    }
    return key;
}
inline vector<Job> queue_jobs(Search& r,int pass){
    vector<Job> jobs;
    for(int d=0;d<r.z.D;d++){
        Job j=focus(r,d);if(j.peak>0)jobs.push_back(j);
    }
    sort(jobs.begin(),jobs.end());
    return jobs;
}
// Fixed length, descending sketch of the added traffic above the network
// with this d removed. Only for proposing tables, never for accepting one.
struct Label {
    array<Int,4> high{};
    int hops=0;
    void push(Int x){
        if(x<=high[3])return;
        for(auto& a:high)if(x>a)swap(a,x);
    }
    bool operator<(const Label& l)const{
        return high<l.high || (high==l.high && hops<l.hops);
    }
};
struct Offer {Label key;Path p;};
struct Proposer {
    Search& r; State& s; Network& z;
    vector<Int> old;
    vector<int> touched;
    vector<Label> best;
    vector<Path> pred;
    vector<Offer> choices;
    vector<int> seen,settled;
    int serial=0;
    int prior_pass=-1, issued=0;
    Proposer(Search& rr):r(rr),s(r.s),z(r.z),old(z.N),best(z.n),pred(z.n),seen(z.n),settled(z.n){}
    vector<Path> make(const Job& job,int pass,const vector<Int>* first=nullptr){
        const auto start=ns();
        int d=job.d, t=job.t; const auto& dem=z.dem[d];
        int src=dem.s, dst=dem.b;
        if(prior_pass!=pass){prior_pass=pass;issued=0;}
        bool dense=r.residual && issued++<r.width;
        int other=(r.grid && z.T>1)?(t+1+pass%(z.T-1))%z.T:t;
        if(dense && z.T==2 && z.limit[1]<3)other=1-t;
        Int h=dem.h[t];
        const auto& orig=s.plan[d][t];
        for(int e:touched)old[e]=0;
        touched.clear(); choices.clear(); serial++;
        auto subtract=[&](int tt){
            z.flow(tt,s.plan[d][tt],dem.h[tt],[&](int e,Int x){
                int i=tt*z.m+e;
                if(!old[i])touched.push_back(i);
                old[i]+=x;
            });
        };
        subtract(t);
        if(other!=t)subtract(other);
        auto extend=[&](Label a,int u,int v){
            a.hops++;
            auto visit=[&](int tt){
                if(!dem.h[tt])return;
                if(!z.reachable(tt,u,v)){a.push(numeric_limits<Int>::max());return;}
                auto price=[&](int e,Int x){
                    int i=tt*z.m+e;
                    Int now=z.tick(i,s.load[i]+(first?(*first)[i]:0)-old[i]+x);
                    if(s.fixed[i] && now>z.floor[i])a.push(numeric_limits<Int>::max());
                    else if(now>z.floor[i])a.push(now);
                };
                z.forward(&z.g[tt].next[v*z.n],u,v,dem.h[tt]*z.g[tt].unit,price);
            };
            visit(t);
            if(other!=t)visit(other);
            return a;
        };
        auto consider=[&](const Path& p){
            if(p==orig || !z.legal(d,t,p))return;
            Label a{};
            for(int j=0;j<p.k;j++)a=extend(a,p[j],p[j+1]);
            choices.push_back({a,p});
        };
        // Extend a prefix by a node segment to the destination. Enumerate
        // middle states by residual bottleneck distance on the sparse network.
        struct Open {
            Label l; int v;
            bool operator<(const Open& a)const{
                if(a.l<l)return true;
                if(l<a.l)return false;
                return v>a.v;
            }
        };
        priority_queue<Open> q;
        pred[src]={0,{src}};best[src]={};seen[src]=serial;
        q.push({{},src});
        int expanded=0;
        while(!q.empty()){
            int u=q.top().v; q.pop();
            if(settled[u]==serial)continue;
            settled[u]=serial;
            Path p=pred[u]; Label l=best[u];
            if(z.reachable(t,u,dst)){
                Path a=p;a[++a.k]=dst;
                if(!(a==orig))choices.push_back({extend(l,u,dst),a});
            }
            if(p.k+1>=z.K)continue;
            if(++expanded>r.breadth && !choices.empty())break;
            auto relax=[&](int v){
                if(v==dst || settled[v]==serial || !z.reachable(t,u,v))return;
                auto a=extend(l,u,v);
                if(seen[v]!=serial || a<best[v]){
                    best[v]=a;seen[v]=serial;pred[v]=p;pred[v][++pred[v].k]=v;
                    q.push({a,v});
                }
            };
            for(int e:z.adj[u])relax(z.arc[e].v);
            // Residual pricing in the node-segment graph. Limit the number
            // of expensive expansions and rotate the sampled destinations.
            if(dense && expanded<=r.breadth){
                int count=min(z.n,r.breadth);
                for(int j=0;j<count;j++)relax((pass*count+j)%z.n);
            }
        }
        // Other reachable intermediate nodes, even if absent from the
        // sparse prefix tree. These are ordinary D1 insert/replace offers.
        int count=min(z.n,r.breadth);
        int begin=(pass*count)%z.n;
        for(int i=0;i<count;i++){
            int v=(begin+i)%z.n;
            if(v!=src && v!=dst && z.reachable(t,src,v) && z.reachable(t,v,dst)){
                Path a{2,{src,v,dst}};
                if(!(a==orig))choices.push_back({extend(extend({},src,v),v,dst),a});
            }
        }
        if(pass>0 || z.n<=128){
            for(int k=0;k<orig.k;k++){
                bool hot=false;
                auto hit=[&](int e,Int){if(e==job.e)hot=true;};
                z.forward(&z.g[t].next[orig[k+1]*z.n],orig[k],orig[k+1],h*z.g[t].unit,hit);
                if(!hot)continue;
                if(orig.k<z.K){
                    for(int i=0;i<count;i++){
                        int v=(begin+i)%z.n;
                        Path a=orig;
                        for(int j=orig.k;j>k;j--)a[j+1]=a[j];
                        a[k+1]=v; a.k++;
                        if(a.k>2)consider(a);
                    }
                }
                for(int pos=max(1,k);pos<=min(k+1,orig.k-1);pos++){
                    Path b=orig;
                    for(int j=pos;j<orig.k;j++)b[j]=b[j+1];
                    b.k--;consider(b);
                    if(orig.k>2)for(int i=0;i<count;i++){
                        b=orig;b[pos]=(begin+i)%z.n;consider(b);
                    }
                }
                break;
            }
        }
        r.stats.offers+=choices.size();
        auto cmp=[](const Offer& a,const Offer& b){
            if(a.key<b.key)return true;
            if(b.key<a.key)return false;
            return a.p.node<b.p.node;
        };
        int keep=min<int>(choices.size(),r.width*3);
        partial_sort(choices.begin(),choices.begin()+keep,choices.end(),cmp);
        vector<Path> out;
        auto add=[&](const Path& p){
            if(find(out.begin(),out.end(),p)==out.end())out.push_back(p);
        };
        for(int i=0;i<keep && int(out.size())<r.width;i++)add(choices[i].p);
        if(r.interval && !first){
            // Do not fill a whole shortlist with paths sharing the same hot
            // link. Include one bypass even if it would lose on its own.
            const Offer* avoid=nullptr;
            Int prior=old[t*z.m+job.e];
            auto relief=[&](const Path& p){
                Int mass=0;
                z.flow(t,p,h,[&](int e,Int x){if(e==job.e)mass+=x;});
                return mass<prior;
            };
            if(!any_of(out.begin(),out.end(),relief)){
                for(auto& cand:choices)
                    if((!avoid || cmp(cand,*avoid)) && relief(cand.p))avoid=&cand;
                if(avoid){
                    if(int(out.size())==r.width)out.pop_back();
                    add(avoid->p);
                }
            }
        }
        add(dem.direct());
        for(int j=0;j<z.T;j++)add(s.plan[d][j]);
        r.stats.propose_ns+=ns()-start;
        return out;
    }
};
} // namespace sr
