#include <dgcpp/cut.hpp>
#include <iostream>

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    {
        Kokkos::ScopeGuard guard(argc,argv);
        auto grid=dgcpp::cartesian(32,32,MPI_COMM_WORLD);
        auto cut=dgcpp::CutGeometry::prepare(grid,{1,1,1},MPI_COMM_WORLD);
        const double area=cut.area(MPI_COMM_WORLD);
        if(!grid.rank) std::cout << "x+y<1, ranks=" << grid.ranks
            << ", backend=" << Kokkos::DefaultExecutionSpace::name()
            << ", area=" << area << " (exact 0.5)\n";
    }
    MPI_Finalize();
}
