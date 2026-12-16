// E19. Enumerate metric edges; return competing one-to-one graph alignments.
// Single-threaded C ABI for the Python offline benchmark; no file/label access.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace {
constexpr int N = 40;
struct Node { double x, y, z, width, height; };
struct Edge { int a,b; double len; };
struct Graph {
    int size;
    std::array<Node,N> pts;
    std::vector<Edge> edges;
    Graph(const double* data, int n) : size(n) {
        for(int i=0;i<n;++i,data+=5) {
            pts[i]={data[0],data[1],data[2],data[3],data[4]};
            for(int j=0;j<i;++j) {
                double d=std::hypot(pts[i].x-pts[j].x,pts[i].y-pts[j].y);
                if(d>=7.4) edges.push_back({j,i,d});
            }
        }
        std::sort(edges.begin(),edges.end(),[](Edge a,Edge b){return a.len<b.len;});
    }
};
using Matches = std::array<int,N>;
struct Pose {
    double c=1,s=0,x=0,y=0,z=0;
};
struct Fit {
    Pose pose;
    Matches m;
    int count=0;
    double score=0,rmse=0,width=0;
};
double sq(double x){return x*x;}

Pose fit(const Graph &a,const Graph &b,const Matches &m,bool elevation,int drop=-1){
    double x=0,y=0,u=0,v=0,z=0,n=0;
    for(int i=0;i<a.size;++i) if(m[i]>=0 && i!=drop){
        auto p=a.pts[i], q=b.pts[m[i]];
        x+=p.x;y+=p.y;u+=q.x;v+=q.y;z+=p.z-q.z;n++;
    }
    x/=n;y/=n;u/=n;v/=n;
    double dot=0,cross=0;
    for(int i=0;i<a.size;++i) if(m[i]>=0 && i!=drop){
        auto p=a.pts[i], q=b.pts[m[i]];
        dot+=(p.x-x)*(q.x-u)+(p.y-y)*(q.y-v);
        cross+=(p.y-y)*(q.x-u)-(p.x-x)*(q.y-v);
    }
    double norm=std::hypot(dot,cross);
    double c=norm>0?dot/norm:1,s=norm>0?cross/norm:0;
    return {c,s,x-c*u+s*v,y-s*u-c*v,elevation?z/n:0};
}

double residual(const Pose &t,Node a,Node b,bool elevation){
    return sq(t.c*b.x-t.s*b.y+t.x-a.x)+sq(t.s*b.x+t.c*b.y+t.y-a.y)
        +(elevation?sq(t.z+b.z-a.z):0);
}

double width(const Graph &g,const Matches &m){
    double x=0,y=0,xx=0,xy=0,yy=0,n=0;
    for(int i=0;i<g.size;++i) if(m[i]>=0){
        Node p=g.pts[i]; x+=p.x;y+=p.y;xx+=sq(p.x);xy+=p.x*p.y;yy+=sq(p.y);n++;
    }
    xx-=x*x/n;xy-=x*y/n;yy-=y*y/n;
    return std::sqrt(std::max(0.,(xx+yy-std::hypot(xx-yy,2*xy))/(2*n)));
}

double shift(const Pose &t,const Pose &r){
    return std::sqrt(std::max(sq(t.x-r.x)+sq(t.y-r.y),
        sq(t.c*t.x+t.s*t.y-r.c*r.x-r.s*r.y)+sq(t.c*t.y-t.s*t.x-r.c*r.y+r.s*r.x))
        +sq(t.z-r.z));
}

void solve(const Graph &a,const Graph &b,bool elevation,double *out){
    if(std::min(a.size,b.size)<4) return;
    double quality[N][N];
    for(int i=0;i<a.size;++i) for(int j=0;j<b.size;++j){
        auto p=a.pts[i],q=b.pts[j];
        double w=std::abs(p.width-q.width), h=std::abs(p.height-q.height);
        quality[i][j]=(w<.22 && h<.45)?std::exp(-.5*(sq(w/.2)+sq(h/.45))):0.;
    }
    std::vector<Fit> options;
    size_t start=0;
    for(auto e:a.edges){
        if(e.len<8.) continue;
        while(start<b.edges.size() && b.edges[start].len<e.len-.6) ++start;
        for(size_t k=start;k<b.edges.size() && b.edges[k].len<=e.len+.6;++k){
            auto f=b.edges[k];
            for(int flip=0;flip<2;++flip){
                std::swap(f.a,f.b);
                if(!quality[e.a][f.a] || !quality[e.b][f.b]) continue;
                if(elevation && std::abs((a.pts[e.a].z-a.pts[e.b].z)
                                        -(b.pts[f.a].z-b.pts[f.b].z))>.6) continue;
                Fit model;
                model.m.fill(-1);
                model.m[e.a]=f.a;model.m[e.b]=f.b;
                for(double radius:{.65,.45,.35}){
                    model.pose=fit(a,b,model.m,elevation);
                    // Both query centres must be local to the other map.
                    if(sq(model.pose.x)+sq(model.pose.y)>sq(15.)) {model.count=0;break;}
                    Matches inverse;inverse.fill(-1);
                    double da[N], db[N];
                    std::fill_n(da,a.size,sq(radius));std::fill_n(db,b.size,sq(radius));
                    model.m.fill(-1);
                    for(int i=0;i<a.size;++i) for(int j=0;j<b.size;++j) {
                        if(!quality[i][j]) continue;
                        const double err=residual(model.pose,a.pts[i],b.pts[j],elevation);
                        if(err<da[i]) {da[i]=err;model.m[i]=j;}
                        if(err<db[j]) {db[j]=err;inverse[j]=i;}
                    }
                    model.count=0;
                    for(int i=0;i<a.size;++i){
                        if(model.m[i]>=0 && inverse[model.m[i]]==i) ++model.count;
                        else model.m[i]=-1;
                    }
                    if(model.count<4) break;
                }
                if(model.count<4 || std::any_of(options.begin(),options.end(),
                    [&](const Fit &other){return other.m==model.m;})) continue;
                auto &t=model.pose;
                t=fit(a,b,model.m,elevation);
                if(sq(t.x)+sq(t.y)>sq(15.)) continue;
                Matches inv; inv.fill(-1);
                for(int i=0;i<a.size;++i) if(model.m[i]>=0){
                    int j=model.m[i];
                    inv[j]=i;
                    double d=residual(t,a.pts[i],b.pts[j],elevation);
                    model.rmse+=d;
                    model.score+=quality[i][j]*std::exp(-.5*d/sq(.25));
                }
                model.rmse=std::sqrt(model.rmse/model.count);
                model.width=std::min(width(a,model.m),width(b,inv));
                options.push_back(model);
            }
        }
    }
    if(options.empty()) return;
    const auto &best=*std::max_element(options.begin(),options.end(),
        [](const Fit &l,const Fit &r){return l.score<r.score;});
    double rival=0, leverage=0;
    for(const Fit &other:options){
        int common=0;
        for(int i=0;i<a.size;++i) common+=(best.m[i]>=0 && best.m[i]==other.m[i]);
        if(2*common<=best.count) rival=std::max(rival,other.score);
    }
    for(int i=0;i<a.size;++i) if(best.m[i]>=0){
        auto t=fit(a,b,best.m,elevation,i);
        leverage=std::max(leverage,shift(best.pose,t));
    }
    auto t=best.pose;
    double values[]={t.c,t.s,t.x,t.y,t.z, double(best.count),best.score,rival,best.width,best.rmse,leverage};
    std::copy_n(values,11,out);
    for(int i=0;i<N;++i) out[11+i]=best.m[i];
}
} // namespace

// Rows correspond to the same canonical centre pairs as Bank.keys.
extern "C" int align_graphs(int n,const double *nodes,const int *counts,int rows,
                            const int *pairs,int elevation,double *out){
    if(n<=0 || rows<=0) return 1;
    std::vector<Graph> graphs;
    for(int i=0;i<n;++i){
        if(counts[i]<0 || counts[i]>N) return 1;
        graphs.emplace_back(nodes+i*N*5,counts[i]);
    }
    for(int i=0;i<rows;++i){
        int a=pairs[2*i],b=pairs[2*i+1];
        if(std::min(a,b)<0 || std::max(a,b)>=n) return 1;
        solve(graphs[a],graphs[b],elevation!=0,out+51*i);
    }
    return 0;
}
