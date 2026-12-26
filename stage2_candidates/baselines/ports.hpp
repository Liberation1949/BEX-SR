// Pricing only. This ports the bounded-hop recurrences from baseline_t2_tcg,
// baseline_t3_srcgp and the one-tier SL2 period master (see provenance.json).
// These real-valued costs do not decide acceptance, ties or P6.
API int khop(int mode,int n,int K,int src,int dst,const double* w,
             const signed char* reach,const int* edges,const double* args,
             double* val,int* pred,int* p,double* ans){
    double vol=args[0], x=args[1], y=args[2], cutoff=args[3];
    int a=edges[0],b=edges[1];
    double constant=x*a+y*b;
    double best=mode==1?cutoff:numeric_limits<double>::infinity();
    int size=0; val[src]=0;
    if(mode==1 && reach[src*n+dst] && w[src*n+dst]<best){
        best=w[src*n+dst];size=1;pred[n+dst]=src;
    }
    for(int k=1;k<=K;k++){
        double bonus=x*min(K-k+1,a)+y*min(K-k+1,b);
        for(int u=0;u<n;u++){
            double du=val[(k-1)*n+u];
            if(!isfinite(du) || (mode==1 && du>=best) ||
                 (mode==2 && du+constant-bonus>=cutoff))continue;
            for(int v=0;v<n;v++){
                if(u==v || !reach[u*n+v])continue;
                double c=w[u*n+v];
                if(mode==2){
                    c=vol*c+(x+y);
                    if(x>0)for(int i=0;i<a;i++)
                        if(edges[2+2*i]==u && edges[3+2*i]==v){c-=2*x;break;}
                    if(y>0)for(int i=a;i<a+b;i++)
                        if(edges[2+2*i]==u && edges[3+2*i]==v){c-=2*y;break;}
                }
                double q=du+c;
                int at=k*n+v;
                if(q<val[at] && (mode!=1 || q<best)){
                    val[at]=q;pred[at]=u;
                    if(mode && v==dst && q<best){best=q;size=k;}
                }
            }
        }
    }
    if(!mode || !size)return 0;
    *ans=best+constant;
    for(int k=size;k>=0;k--){
        p[k]=dst;if(k>0)dst=pred[k*n+dst];
    }
    return size+1;
}
// Current contributions on a chosen link, nonnegative exact units. This is
// equivalent to the inverse lists in SRLS and the scan in SL3.
API int contributors(int t,int e,Int* out){
    for(int d=0;d<z->D;d++){
        Int x=0;
        z->flow(t,st->plan[d][t],z->dem[d].h[t],[&](int a,Int v){if(a==e)x+=v;});
        out[d]=x;
    }
    return 0;
}
// SRLS proposal objective is the period peak, then sum of squares.
// No acceptance as a certificate: public scores use the full saved plan.
API int local_peak(int t,int d,int k,const int* nodes,Int* result,int apply){
    int valid=0;
    int code=checked([&](){
        check(d>=0 && d<z->D && t>=0 && t<z->T && k>=1 && k<=z->K,"SRLS move");
        if(!run){
            Int p[14]={0,0,0,1,0,1,1,1,1,0,1,0};
            run=make_unique<Search>(*st,p);
        }
        Row row=st->plan[d]; Path path{k};
        copy_n(nodes,k+1,path.node.begin()); row[t]=path;
        array<int,H> c;
        if(!run->feasible(d,row,-1,nullptr,c))return;
        auto& dx=run->delta;
        dx.clear();dx.change(d,t,path);
        if(!dx.test())return;
        Wide sq=0; Int top=0;
        for(int j=0;j<z->m;j++){
            int i=t*z->m+j; Int prev=st->q[i],q=prev;
            if(dx.diff[i]){
                q=z->tick(i,st->load[i]+dx.diff[i]);
                check(max(prev,q)<(Int(1)<<50),"SRLS proposal range");
                sq+=(Wide(q)*q-Wide(prev)*prev);
            }
            top=max(top,q);
        }
        check(sq<=numeric_limits<Int>::max() && sq>=numeric_limits<Int>::min(),"SRLS square tie");
        result[0]=top;result[1]=Int(sq);
        if(apply){dx.apply();st->plan[d]=row;st->used=c;}
        valid=1;
    });
    return code<0?code:valid;
}
// Exact period comparison within the one-tier lookahead subproblem.
API int single_period(int t,const int* rows,Int* ticks){
    return checked([&](){
        vector<Int> amt(z->m);
        for(int d=0;d<z->D;d++){
            Path p{*rows++};
            check(p.k>0 && p.k<=z->K,"period path length");
            for(int j=0;j<=p.k;j++)p[j]=*rows++;
            check(z->legal(d,t,p),"period route");
            z->flow(t,p,z->dem[d].h[t],[&](int a,Int x){amt[a]+=x;});
        }
        for(int i=0;i<z->m;i++)ticks[i]=z->tick(t*z->m+i,amt[i]);
    });
}
