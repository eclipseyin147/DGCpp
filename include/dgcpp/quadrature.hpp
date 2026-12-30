#pragma once
#include "cut.hpp"
#include <algorithm>
#include <array>
#include <numbers>
#include <vector>

namespace dgcpp {
using Vec = Kokkos::Array<double,3>;
struct Box { Vec lo,hi; };

// Reuse x-slab halo exchange. The column index is (j*Nz+k), z fastest.
struct Cartesian {
    Grid slabs;
    int dim, nz;
    Vec h;
    KOKKOS_INLINE_FUNCTION int local(int i,int j,int k=0) const {
        return j<0 || j>=slabs.ny/nz || k<0 || k>=nz ? -1 : slabs.local(i,j*nz+k);
    }
    KOKKOS_INLINE_FUNCTION Box box(int l) const {
        const int ijk[3]={slabs.column(l),(l%slabs.ny)/nz,l%nz};
        Box b{};
        for(int d=0;d<3;++d) {
            b.lo[d]=ijk[d]*h[d];
            b.hi[d]=(ijk[d]+1)*h[d];
        }
        return b;
    }
    KOKKOS_INLINE_FUNCTION Id faceId(int l,int axis,int side) const {
        // Unique face slot attached to its lower vertex, independent of rank.
        const Id i=slabs.column(l)+(axis==0 && side);
        const Id j=(l%slabs.ny)/nz+(axis==1 && side);
        const Id k=l%nz+(axis==2 && side);
        return ((i*(Id(slabs.ny/nz)+1)+j)*(Id(nz)+1)+k)*3+axis;
    }
};
inline Cartesian planar(Grid g) { return {g,2,1,{g.dx,g.dy,1}}; }
inline Cartesian cartesian3d(int nx,int ny,int nz,MPI_Comm comm,Vec lengths={1,1,1}) {
    if(ny<=0 || nz<=0 || Id(ny)*nz>INT_MAX || !(lengths[2]>0) || !std::isfinite(lengths[2]))
        throw std::invalid_argument("Invalid 3D dimensions");
    auto g=cartesian(nx,ny*nz,comm,lengths[0],lengths[1]);
    return {g,3,nz,{g.dx,lengths[1]/ny,lengths[2]/nz}};
}

// phi = sum_d f_d(x_d) - level. Negative is active.
// Positive radii describe a disk/ball; keepOutside reverses the normal.
struct Shape {
    Vec center, linear;
    double radius,level;
    bool keepOutside;
    static Shape ball(Vec c,double r,bool outside=false) {
        if(!(r>0) || !std::isfinite(r*r)) throw std::invalid_argument("Invalid radius");
        return {c,{},r,r*r,outside};
    }
    static Shape halfspace(Vec n,double offset) { return {{},n,0,offset,false}; }
    double term(int d,double x) const {
        const double t=x-center[d];
        return radius ? t*t : linear[d]*x;
    }
};

struct Node { Vec x,normal; double w; };
struct Rules {
    Kokkos::View<Id*> offsets;
    Kokkos::View<Node*> points;
};
namespace detail {
struct RuleBuilder {
    std::vector<Id> offsets{0};
    std::vector<Node> points;
    void finish() { offsets.push_back(Id(points.size())); }
    template<class T> static Kokkos::View<T*> upload(const std::vector<T>& src) {
        Kokkos::View<T*> v("quadrature",src.size());
        auto m=Kokkos::create_mirror_view(v);
        std::copy(src.begin(),src.end(),m.data());
        Kokkos::deep_copy(v,m);
        return v;
    }
    Rules build() const { return {upload(offsets),upload(points)}; }
};

struct Gauss {
    std::vector<std::pair<double,double>> rule;
    explicit Gauss(int n) {
        if(n<1 || n>32) throw std::invalid_argument("Expected 1..32 Gauss points per dimension");
        // P_n(t_i)=0, w_i=2/((1-t_i^2) P'_n(t_i)^2). Exact up to degree 2n-1.
        for(int i=0;i<n;++i) {
            double t=std::cos(std::numbers::pi*(i+.75)/(n+.5));
            double dp=0;
            for(int it=0;it<32;++it) {
                double a=1,b=t;
                for(int k=2;k<=n;++k) {
                    const double v=((2*k-1)*t*b-(k-1)*a)/k;
                    a=b; b=v;
                }
                dp=n*(a-t*b)/(1-t*t);
                t-=b/dp;
                if(std::abs(b/dp)<2e-16) break;
            }
            rule.emplace_back(t,2/((1-t*t)*dp*dp));
        }
    }
    template<class F> void apply(double a,double b,bool smooth,F fn) const {
        if(!(a<b)) return;
        const double h=(b-a)/2;
        for(auto [t,w]:rule) {
            // x=m+h*sin(pi*t/2) cancels square-root singularities at tangencies.
            if(smooth) {
                const double u=t*std::numbers::pi/2;
                fn(a+h*(1+std::sin(u)),w*h*std::numbers::pi/2*std::cos(u));
            } else fn(a+h*(1+t),w*h);
        }
    }
};

// Split projected intervals wherever a root crosses a box edge or a turning point.
// This also finds a closed interface wholly inside a cell (no corner sign change).
struct Slicer {
    const Gauss& gauss;
    Shape shape;
    Box box;
    int dim;
    RuleBuilder& volume;
    RuleBuilder* wall;
    int axis[3]{};
    int count=0;
    Vec x{},faceNormal{};

    void roots(int d,double rhs,std::vector<double>& out) const {
        if(shape.radius) {
            if(rhs<0) return;
            const double h=std::sqrt(rhs);
            out.push_back(shape.center[d]-h);
            if(h>0) out.push_back(shape.center[d]+h);
        } else if(shape.linear[d]!=0) out.push_back(rhs/shape.linear[d]);
    }
    void events(int k,int d,double rhs,std::vector<double>& out) const {
        if(k==count) { roots(d,rhs,out); return; }
        const int e=axis[k];
        events(k+1,d,rhs-shape.term(e,box.lo[e]),out);
        events(k+1,d,rhs-shape.term(e,box.hi[e]),out);
        if(shape.radius && box.lo[e]<shape.center[e] && shape.center[e]<box.hi[e])
            events(k+1,d,rhs,out);
    }
    void slice(int k,double rhs,double w) {
        const int d=axis[k];
        const double a=box.lo[d], b=box.hi[d];
        const bool last=k+1==count;
        std::vector<double> cuts;
        events(k+1,d,rhs,cuts);
        std::sort(cuts.begin(),cuts.end());
        cuts.erase(std::unique(cuts.begin(),cuts.end()),cuts.end());
        if(last && wall) for(double r:cuts) {
            if(r<a || r>b) continue;
            x[d]=r;
            Vec n{};
            double norm=0;
            for(int j=0;j<dim;++j) {
                n[j]=shape.radius ? 2*(x[j]-shape.center[j]) : shape.linear[j];
                norm+=n[j]*n[j];
            }
            // On a coincident Cartesian face only the active cell owns the wall.
            if((r==a && n[d]>=0) || (r==b && n[d]<=0) || n[d]==0) continue;
            norm=std::sqrt(norm);
            // Graph metric dS = |grad phi|/|partial_d phi| dx_perp.
            const double weight=w*norm/std::abs(n[d]);
            for(int j=0;j<dim;++j) n[j]*=(shape.keepOutside ? -1 : 1)/norm;
            wall->points.push_back({x,n,weight});
        }
        double lo=a;
        cuts.push_back(b);
        for(double hi:cuts) {
            if(hi<=lo || hi>b) continue;
            if(!last || ((shape.term(d,(lo+hi)/2)<rhs)!=shape.keepOutside)) {
                gauss.apply(lo,hi,!last && shape.radius,[&](double v,double weight) {
                    x[d]=v;
                    if(last) volume.points.push_back({x,faceNormal,w*weight});
                    else slice(k+1,rhs-shape.term(d,v),w*weight);
                });
            }
            lo=hi;
        }
    }
    void tensor(int k,double w) {
        if(k==count) { volume.points.push_back({x,faceNormal,w}); return; }
        int d=axis[k];
        gauss.apply(box.lo[d],box.hi[d],false,[&](double v,double weight) {
            x[d]=v; tensor(k+1,w*weight);
        });
    }
    Kind run(int fixed=-1,int side=0) {
        double rhs=shape.level,low=0,high=0;
        for(int d=0;d<dim;++d) {
            if(d==fixed) {
                x[d]=side ? box.hi[d] : box.lo[d];
                faceNormal[d]=side ? 1 : -1;
                rhs-=shape.term(d,x[d]);
                continue;
            }
            axis[count++]=d;
            double a=shape.term(d,box.lo[d]),b=shape.term(d,box.hi[d]);
            low+=shape.radius && box.lo[d]<=shape.center[d] && shape.center[d]<=box.hi[d]
                     ? 0 : std::min(a,b);
            high+=std::max(a,b);
        }
        // Aligned planes at an endpoint still need a wall rule.
        const bool full=shape.keepOutside ? low>=rhs : high<=rhs;
        const bool empty=shape.keepOutside ? high<=rhs : low>=rhs;
        if(empty) return Kind::solid;
        if(full && (shape.radius || !wall || high<rhs)) {
            tensor(0,1); return Kind::regular;
        }
        if(!shape.radius) {
            int best=0;
            for(int k=1;k<count;++k)
                if(std::abs(shape.linear[axis[k]])>std::abs(shape.linear[axis[best]])) best=k;
            std::swap(axis[best],axis[count-1]);
        }
        const auto start=wall ? wall->points.size() : 0;
        slice(0,rhs,1);
        return full && wall && start==wall->points.size() ? Kind::regular : Kind::cut;
    }
};
} // namespace detail

struct CutRules {
    Cartesian grid;
    Rules volume,wall,faces; // face row = (cell*dim+axis)*2+side
    Kokkos::View<Kind*> kinds;
    Kokkos::View<int*> cutIds,regularIds;

    static CutRules prepare(Cartesian grid,Shape shape,int order) {
        detail::Gauss gauss(order);
        detail::RuleBuilder vol,surface,face;
        std::vector<Kind> kinds;
        std::vector<int> cuts,regular;
        double norm=0;
        for(int d=0;d<grid.dim;++d) {
            if(!std::isfinite(shape.center[d])) throw std::invalid_argument("Invalid center");
            norm+=shape.linear[d]*shape.linear[d];
        }
        if(!std::isfinite(shape.level) || !std::isfinite(norm) || (!shape.radius && norm==0))
            throw std::invalid_argument("Invalid implicit function");
        for(int l=0;l<grid.slabs.owned();++l) {
            const auto box=grid.box(l);
            const Kind k=detail::Slicer{gauss,shape,box,grid.dim,vol,&surface}.run();
            kinds.push_back(k);
            if(k==Kind::cut) cuts.push_back(l);
            if(k==Kind::regular) regular.push_back(l);
            vol.finish(); surface.finish();
            // Both ranks evaluate the same global face coordinates and axis order.
            for(int d=0;d<grid.dim;++d) for(int s=0;s<2;++s) {
                if(k!=Kind::solid)
                    detail::Slicer{gauss,shape,box,grid.dim,face,nullptr}.run(d,s);
                face.finish();
            }
        }
        return {grid,vol.build(),surface.build(),face.build(),detail::RuleBuilder::upload(kinds),
                detail::RuleBuilder::upload(cuts),detail::RuleBuilder::upload(regular)};
    }
};

// One team per ragged row. TeamThreadRange reduction avoids global atomics.
template<class F>
Kokkos::View<double*> integrate(Rules rule,F f) {
    using Policy=Kokkos::TeamPolicy<>;
    const int rows=rule.offsets.extent_int(0)-1;
    Kokkos::View<double*> result("integrals",rows);
    Kokkos::parallel_for("weighted integrals",Policy(rows,Kokkos::AUTO),
        KOKKOS_LAMBDA(const Policy::member_type& team) {
            const int l=team.league_rank();
            double sum=0;
            Kokkos::parallel_reduce(Kokkos::TeamThreadRange(team,rule.offsets(l),rule.offsets(l+1)),
                [&](Id q,double& v) {
                    const auto& p=rule.points(q);
                    v+=p.w*f(p);
                },sum);
            Kokkos::single(Kokkos::PerTeam(team),[&](){result(l)=sum;});
        });
    return result;
}
} // namespace dgcpp
