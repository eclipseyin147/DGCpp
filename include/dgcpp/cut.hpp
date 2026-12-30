#pragma once
#include "grid.hpp"

namespace dgcpp {
// Fluid is a*x + b*y < c. The wall normal points out of the fluid.
struct Plane {
    double a,b,c;
    KOKKOS_INLINE_FUNCTION double phi(Point p) const { return a*p.x+b*p.y-c; }
};
enum class Kind : unsigned char { solid, regular, cut };
enum Side { west, east, south, north };
struct Segment {
    Point mid;
    double length;
};
struct Cell {
    Kind kind;
    double fraction;
    Point centroid;
    Segment open[4], wall;
};

KOKKOS_INLINE_FUNCTION Segment segment(Point p, Point q) {
    double x=q.x-p.x, y=q.y-p.y;
    return {{(p.x+q.x)*0.5,(p.y+q.y)*0.5},Kokkos::sqrt(x*x+y*y)};
}

KOKKOS_INLINE_FUNCTION Cell clip(Grid g,int i,int j,Plane plane) {
    // CCW traversal. Snap neither small volumes nor small level-set values.
    const Point corner[4]={{i*g.dx,j*g.dy},{(i+1)*g.dx,j*g.dy},
                            {(i+1)*g.dx,(j+1)*g.dy},{i*g.dx,(j+1)*g.dy}};
    const int side[4]={south,east,north,west};
    Point poly[6], hit[2];
    int count=0, nh=0, inside=0;
    Cell cell{};
    for(int k=0;k<4;++k) {
        const Point p=corner[k], q=corner[(k+1)%4];
        const double s=plane.phi(p), t=plane.phi(q);
        if(s<0) { poly[count++]=p; ++inside; }
        if((s<0)!=(t<0)) {
            // phi(p + lambda*(q-p)) = 0  =>  lambda = s/(s-t).
            const double lambda=s/(s-t);
            const Point z=s==0 ? p : t==0 ? q :
                Point{p.x+lambda*(q.x-p.x),p.y+lambda*(q.y-p.y)};
            poly[count++]=z;
            hit[nh++]=z;
            cell.open[side[k]]=s<0 ? segment(p,z) : segment(z,q);
        } else if(s<0) cell.open[side[k]]=segment(p,q);
    }
    if(!inside) return cell;
    if(nh==2) cell.wall=segment(hit[0],hit[1]);
    cell.kind=cell.wall.length>0 ? Kind::cut : Kind::regular;

    // Triangle fan about a polygon vertex avoids cancellation near distant origins.
    // 2A = sum cross(p_k-o,p_{k+1}-o), C = sum A_k*C_k / A.
    Point o=poly[0];
    double twice=0, mx=0, my=0;
    for(int k=1;k+1<count;++k) {
        const Point u=poly[k], v=poly[k+1];
        const double w=(u.x-o.x)*(v.y-o.y)-(v.x-o.x)*(u.y-o.y);
        twice+=w;
        mx+=w*(o.x+u.x+v.x);
        my+=w*(o.y+u.y+v.y);
    }
    cell.fraction=twice/(2*g.dx*g.dy);
    cell.centroid={mx/(3*twice),my/(3*twice)};
    return cell;
}

struct CutGeometry {
    Grid grid;
    Point normal;
    Kokkos::View<Cell*> cells;
    Kokkos::View<int*> cutIds, regularIds;

    static CutGeometry prepare(Grid g,Plane plane,MPI_Comm comm) {
        const double norm=std::hypot(plane.a,plane.b);
        if(!(norm>0) || !std::isfinite(norm) || !std::isfinite(plane.c))
            throw std::invalid_argument("Invalid cutting plane");
        Kokkos::View<Cell*> cells("cell metrics",g.size());
        Kokkos::parallel_for("clip",g.owned(),KOKKOS_LAMBDA(int l){
            cells(l)=clip(g,g.column(l),l%g.ny,plane);
        });
        // Canonical owner is the cell on the negative axis side.
        // Transfer owned geometry once, then use its east/north segment verbatim.
        exchange(g,comm,cells);
        Kokkos::parallel_for("canonical faces",g.owned(),KOKKOS_LAMBDA(int l) {
            const int i=g.column(l), j=l%g.ny;
            if(i>0) cells(l).open[west]=cells(g.local(i-1,j)).open[east];
            if(j>0) cells(l).open[south]=cells(l-1).open[north];
        });
        auto select=[&](Kind kind) {
            Kokkos::View<int*> indices("active indices",g.owned());
            int n=0;
            Kokkos::parallel_scan("compact",g.owned(),
                KOKKOS_LAMBDA(int l,int& pos,bool final) {
                    if(cells(l).kind==kind) {
                        if(final) indices(pos)=l;
                        ++pos;
                    }
                },n);
            Kokkos::resize(indices,n);
            return indices;
        };
        return {g,{plane.a/norm,plane.b/norm},cells,select(Kind::cut),select(Kind::regular)};
    }

    double area(MPI_Comm comm) const {
        auto view=cells;
        double local=0, total=0;
        Kokkos::parallel_reduce("fluid area",grid.owned(),KOKKOS_LAMBDA(int l,double& sum){
            sum+=view(l).fraction;
        },local);
        local*=grid.dx*grid.dy;
        MPI_Allreduce(&local,&total,1,MPI_DOUBLE,MPI_SUM,comm);
        return total;
    }
};
} // namespace dgcpp
