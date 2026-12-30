#pragma once
#include <Kokkos_Core.hpp>
#include <mpi.h>
#include <cmath>
#include <climits>
#include <type_traits>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace dgcpp {
using Id = std::int64_t;
struct Point { double x, y; };

// Device copy: y varies fastest. Owned columns first, then west/east ghosts.
struct Grid {
    int nx, ny, begin, columns, rank, ranks;
    double dx, dy;
    KOKKOS_INLINE_FUNCTION int owned() const { return columns * ny; }
    KOKKOS_INLINE_FUNCTION int size() const {
        return owned() + ((rank > 0) + (rank + 1 < ranks)) * ny;
    }
    KOKKOS_INLINE_FUNCTION int local(int i, int j) const {
        if (j < 0 || j >= ny || i < 0 || i >= nx) return -1;
        if (i == begin - 1) return owned() + j;
        if (i == begin + columns) return owned() + (rank > 0 ? ny : 0) + j;
        return i >= begin && i < begin + columns ? (i - begin)*ny + j : -1;
    }
    KOKKOS_INLINE_FUNCTION int column(int lid) const {
        if (lid < owned()) return begin + lid / ny;
        return rank > 0 && lid < owned()+ny ? begin-1 : begin+columns;
    }
    KOKKOS_INLINE_FUNCTION Id global(int lid) const {
        return Id(column(lid))*ny + lid%ny;
    }
    // Vertical faces first, horizontal faces second. IDs survive repartitioning.
    KOKKOS_INLINE_FUNCTION Id face(int i, int j, int axis) const {
        return axis == 0 ? Id(i)*ny+j : (Id(nx)+1)*ny+Id(i)*(Id(ny)+1)+j;
    }
};

inline Grid cartesian(int nx, int ny, MPI_Comm comm, double lx=1, double ly=1) {
    int r, n;
    MPI_Comm_rank(comm,&r);
    MPI_Comm_size(comm,&n);
    if (nx<n || ny<=0 || !std::isfinite(lx) || !std::isfinite(ly) ||
        !(lx>0 && ly>0) || (Id(nx/n)+3)*ny > std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid grid dimensions or too many MPI ranks");
    // Distribute the remainder without gaps: i_begin = floor(rank*Nx/P).
    const int first = int(Id(nx)*r/n);
    return {nx,ny,first,int(Id(nx)*(r+1)/n)-first,r,n,lx/nx,ly/ny};
}

// Host-staged, one column per neighbor. Only transfer boundary slices.
// All ranks invoke in the same order. Tags 41/42 are reserved on comm.
template<class T>
void exchange(Grid g, MPI_Comm comm, Kokkos::View<T*> data, bool ownerToEastOnly=false) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (data.extent(0)!=size_t(g.size()) || size_t(g.ny)>INT_MAX/sizeof(T))
        throw std::invalid_argument("Invalid halo buffer");
    if (g.ranks==1) return;
    const int west=g.rank==0 ? MPI_PROC_NULL : g.rank-1;
    const int east=g.rank+1==g.ranks ? MPI_PROC_NULL : g.rank+1;
    Kokkos::View<T*,Kokkos::HostSpace> send("send",g.ny), recv("recv",g.ny);
    auto slice = [&](int start) {
        return Kokkos::subview(data,Kokkos::pair<int,int>(start,start+g.ny));
    };
    auto transfer = [&](int src, int dst, int from, int to, int tag) {
        if (dst!=MPI_PROC_NULL) Kokkos::deep_copy(send,slice(from));
        const int bytes=int(g.ny*sizeof(T));
        MPI_Sendrecv(send.data(),bytes,MPI_BYTE,dst,tag,recv.data(),bytes,MPI_BYTE,
                     src,tag,comm,MPI_STATUS_IGNORE);
        if (src!=MPI_PROC_NULL) Kokkos::deep_copy(slice(to),recv);
    };
    transfer(west,east,g.owned()-g.ny,g.owned(),41);
    if (!ownerToEastOnly)
        transfer(east,west,0,g.owned()+(g.rank>0 ? g.ny : 0),42);
}
} // namespace dgcpp
