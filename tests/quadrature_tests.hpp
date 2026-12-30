#pragma once
#include <dgcpp/quadrature.hpp>
#include <iomanip>

struct Moment {
    int mode;
    double center;
    KOKKOS_INLINE_FUNCTION double operator()(const Node& q) const {
        const double x=q.x[0]-center;
        if(mode==1) return x*x*x*x*x*x;
        if(mode==2) return q.normal[0];
        if(mode==3) return q.x[0]*q.normal[0]+q.x[1]*q.normal[1]+q.x[2]*q.normal[2];
        if(mode==4) return q.x[0]*q.x[0]*q.x[1]*q.x[2];
        return 1;
    }
};
double total(Rules r,Moment f={}) {
    auto a=integrate(r,f);
    double sum=0;
    Kokkos::parallel_reduce("moment sum",a.extent_int(0),
        KOKKOS_LAMBDA(int i,double& s){s+=a(i);},sum);
    MPI_Allreduce(MPI_IN_PLACE,&sum,1,MPI_DOUBLE,MPI_SUM,world);
    return sum;
}
void closeMoment(double value,double expected,double tol,const char* label) {
    if(!(std::abs(value-expected)<=tol)) {
        std::cerr << std::setprecision(15) << label << " got " << value << " expected " << expected << '\n';
        check(false,label);
    }
}
void closure(const CutRules& r,double tol) {
    auto v=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},integrate(r.volume,Moment{}));
    for(int m:{2,3}) {
        auto f=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},integrate(r.faces,Moment{m,0}));
        auto w=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},integrate(r.wall,Moment{m,0}));
        double maxError=0;
        for(int l=0;l<r.grid.slabs.owned();++l) {
            double sum=w(l);
            for(int j=0;j<2*r.grid.dim;++j) sum+=f(2*r.grid.dim*l+j);
            const double e=std::abs(sum-(m==3 ? r.grid.dim*v(l) : 0));
            check(std::isfinite(e),"finite geometry");
            maxError=std::max(maxError,e);
        }
        closeMoment(maxError,0,tol,"cell divergence theorem");
    }
}
void ballTest(Cartesian grid,Vec center,double radius,bool exterior=false) {
    const auto shape=Shape::ball(center,radius,exterior);
    const int d=grid.dim;
    const double vol=std::numbers::pi*radius*radius*(d==2 ? 1 : 4*radius/3);
    const double exact=exterior ? 1-vol : vol;
    const double surface=d*vol/radius;
    const double coarse=total(CutRules::prepare(grid,shape,4).volume);
    auto q=CutRules::prepare(grid,shape,14);
    const double fine=total(q.volume), area=total(q.wall);
    if(!grid.slabs.rank) std::cout << std::scientific << std::setprecision(5)
        << d << "D exterior=" << exterior << " |dV| n=4 " << std::abs(coarse-exact)
        << " n=14 " << std::abs(fine-exact) << " |dS| " << std::abs(area-surface) << '\n';
    closeMoment(fine,exact,2e-10,"ball measure");
    closeMoment(area,surface,2e-8,"surface measure");
    if(!exterior) {
        // Mean of (x-c_x)^6 on a d-ball = 15 R^6 / ((d+2)(d+4)(d+6)).
        const double sixth=15*vol*std::pow(radius,6)/((d+2)*(d+4)*(d+6));
        closeMoment(total(q.volume,{1,center[0]}),sixth,2e-8*sixth,"sixth moment");
    }
    closure(q,2e-8);
}
void quadratureTests() {
    auto g=cartesian3d(5,3,3,world);
    if(!g.slabs.rank) std::cout << "backend=" << Kokkos::DefaultExecutionSpace::name() << '\n';
    ballTest(planar(cartesian(5,4,world)),{.47,.51,0},.32);
    ballTest(g,{.47,.51,.48},.32);
    ballTest(g,{.47,.51,.48},.32,true);
    ballTest(g,{.1,.15,.15},.06);
    auto plane=CutRules::prepare(g,Shape::halfspace({1,1,1},1),4);
    near(total(plane.volume),1./6,"simplex volume");
    near(total(plane.wall),std::sqrt(3.)/2,"simplex area");
    // Integral x^2*y*z over the unit simplex = 2!1!1! / 7!
    near(total(plane.volume,{4,0}),1./2520,"mixed polynomial");
    closure(plane,2e-12);
    auto axis=CutRules::prepare(g,Shape::halfspace({1,0,0},.4),3);
    near(total(axis.wall),1,"aligned plane");
    closure(axis,2e-12);
    const auto slabs=g.slabs;
    Kokkos::View<Id*> ids("3D ids",slabs.size());
    Kokkos::parallel_for("assign 3D ids",slabs.owned(),KOKKOS_LAMBDA(int i){ids(i)=slabs.global(i);});
    exchange(slabs,world,ids);
    auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},ids);
    for(int l=0;l<slabs.size();++l) {
        check(h(l)==slabs.global(l),"3D halo");
        check(g.local(slabs.column(l),(l%slabs.ny)/g.nz,l%g.nz)==l,"3D index");
    }
}
