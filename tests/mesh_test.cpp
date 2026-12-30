#include <dgcpp/cut.hpp>
#include <iostream>
#include <cstdlib>

using namespace dgcpp;
constexpr auto world=MPI_COMM_WORLD;
int errors=0;

void check(bool ok,const char* name) {
    if(!ok && ++errors<=5) std::cerr << "Failed: " << name << '\n';
}
void near(double a,double b,const char* name) {
    check(std::abs(a-b)<2e-12,name);
}

void test(Grid g,Plane p,double area,double cx,double cy,double length) {
    auto geo=CutGeometry::prepare(g,p,world);
    near(geo.area(world),area,"area");
    auto cells=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},geo.cells);
    double sums[3]={};
    int cuts=0, regular=0;
    for(int l=0;l<g.owned();++l) {
        auto c=cells(l);
        const double a=c.fraction*g.dx*g.dy;
        check(c.fraction>=0 && c.fraction<=1+1e-13,"fraction");
        sums[0]+=a*c.centroid.x;
        sums[1]+=a*c.centroid.y;
        sums[2]+=c.wall.length;
        cuts+=c.kind==Kind::cut;
        regular+=c.kind==Kind::regular;
        auto f=c.open;
        // Divergence theorem: integral n ds = 0, integral x_i*n_i ds = area.
        const double wx=c.wall.length*geo.normal.x, wy=c.wall.length*geo.normal.y;
        near(f[east].length-f[west].length+wx,0,"x closure");
        near(f[north].length-f[south].length+wy,0,"y closure");
        near(f[east].mid.x*f[east].length-f[west].mid.x*f[west].length+
             wx*c.wall.mid.x,a,"x moment");
        near(f[north].mid.y*f[north].length-f[south].mid.y*f[south].length+
             wy*c.wall.mid.y,a,"y moment");
        const int left=g.local(g.column(l)-1,l%g.ny);
        if(left>=0) check(cells(left).open[east].length==f[west].length,"shared face");
    }
    check(geo.cutIds.extent_int(0)==cuts && geo.regularIds.extent_int(0)==regular,"batches");
    MPI_Allreduce(MPI_IN_PLACE,sums,3,MPI_DOUBLE,MPI_SUM,world);
    near(sums[0],area*cx,"first moment x");
    near(sums[1],area*cy,"first moment y");
    near(sums[2],length,"wall length");
}

// Independent two-cell reference. Integrate u=1+x+2y over x+y<3/4.
// At x=1/2, integral_0^(1/4) (3/2+2y) dy = 7/16.
void twoCells() {
    auto g=cartesian(2,1,world);
    auto geo=CutGeometry::prepare(g,{1,1,.75},world);
    auto cells=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},geo.cells);
    auto u=[](Point p) { return 1+p.x+2*p.y; };
    double balance=0;
    for(int l=0;l<g.owned();++l) {
        const bool left=g.global(l)==0;
        const auto c=cells(l);
        const auto f=c.open[left ? east : west];
        near(c.fraction*g.dx*g.dy*u(c.centroid),left ? 7./16 : 7./128,"linear volume integral");
        near(f.length*u(f.mid),7./16,"linear face integral");
        balance+=(left ? 1 : -1)*f.length*u(f.mid);
    }
    MPI_Allreduce(MPI_IN_PLACE,&balance,1,MPI_DOUBLE,MPI_SUM,world);
    near(balance,0,"flux cancellation");
}

#include "quadrature_tests.hpp"
void run() {
    quadratureTests();
    auto g=cartesian(11,7,world);
    Kokkos::View<Id*> ids("ids",g.size());
    Kokkos::parallel_for("owned",g.owned(),KOKKOS_LAMBDA(int l){ids(l)=g.global(l);});
    exchange(g,world,ids);
    auto h=Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{},ids);
    for(int l=0;l<g.size();++l) {
        check(h(l)==g.global(l),"halo global ID");
        check(g.local(g.column(l),l%g.ny)==l,"local inverse");
    }
    test(g,{1,0,2},1,.5,.5,0);
    test(g,{1,0,-1},0,0,0,0);
    test(g,{1,1,1},.5,1./3,1./3,std::sqrt(2.));
    test(g,{-1,-1,-1},.5,2./3,2./3,std::sqrt(2.));
    test(g,{1,0,.37},.37,.185,.5,1);
    test(cartesian(8,8,world),{1,0,.5},.5,.25,.5,1);
    test(cartesian(8,8,world),{1,1,1},.5,1./3,1./3,std::sqrt(2.));
    test(g,{1,1,1e-6},5e-13,1e-6/3,1e-6/3,std::sqrt(2.)*1e-6);
    if(g.ranks<=2) twoCells();
    if(g.ranks<=2) test(cartesian(2,1,world),{1,1,.75},.28125,.25,.25,.75*std::sqrt(2.));
}

int main(int argc,char** argv) {
    const int expected=argc==2 ? std::atoi(argv[1]) : 1;
    MPI_Init(&argc,&argv);
    int actual;
    MPI_Comm_size(world,&actual);
    check(actual==expected,"MPI launcher rank count");
    {
        Kokkos::ScopeGuard guard(argc,argv);
        run();
    }
    MPI_Allreduce(MPI_IN_PLACE,&errors,1,MPI_INT,MPI_SUM,world);
    int rank,size;
    MPI_Comm_rank(world,&rank);
    MPI_Comm_size(world,&size);
    if(!rank) std::cout << "ranks=" << size << ", errors=" << errors << '\n';
    MPI_Finalize();
    return errors ? 1 : 0;
}

