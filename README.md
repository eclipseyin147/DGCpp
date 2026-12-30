# DGCPP

独立 C++20 工程。M0 先验证二维均匀笛卡尔背景网格、静态半平面切割和 MPI 分区。Kokkos 默认启用 CUDA 和 OpenMP 后端，跨进程使用 MPI。Windows 通过工程内 `ports/msmpi` overlay 将 msmpi 端口替换为 Intel MPI。

## Windows 构建和测试

在 VS 2022 开发环境中运行，要求 Intel oneAPI MPI 的 I_MPI_ROOT 已设置。构建目录使用 build-intel。换 MPI 发行版时请使用新目录。

```powershell
$env:VCPKG_ROOT = "F:\vcpkg"
cmake -S . -B build-intel -G "Visual Studio 17 2022" -A x64 `
  "-DCMAKE_TOOLCHAIN_FILE=$env:VCPKG_ROOT/scripts/buildsystems/vcpkg.cmake" `
  "-DMPIEXEC_EXECUTABLE=$env:I_MPI_ROOT/bin/mpiexec.exe"
cmake --build build-intel --config Release --parallel 4
ctest --test-dir build-intel -C Release --output-on-failure
& "$env:I_MPI_ROOT/bin/mpiexec.exe" -n 2 .\build-intel\Release\cut_demo.exe
```

本地 overlay 端口统一放在 `ports/` 下（`kokkos` 锁定 4.7.01，`msmpi` 为 Intel MPI 包装，`ginkgo` 含 MSVC 补丁），由 `vcpkg-configuration.json` 自动加载，不依赖外部 overlay 路径。Kokkos 默认启用 `cuda` 和 `openmp` 后端，CMake 默认启用 CUDA 语言编译并用 `nvcc` 编译示例与测试，无需指定 `VCPKG_MANIFEST_FEATURES`。其余可选 vcpkg manifest features 为 `ginkgo`、`ginkgo-mpi`，示例为 `-DVCPKG_MANIFEST_FEATURES=ginkgo-mpi`。

## 数据约定

- [grid.hpp](include/dgcpp/grid.hpp) 的 Grid 是可复制到设备的描述符。区域为 [0,Lx] × [0,Ly]。x 方向按 floor(r Nx/P) 切分，要求 Nx ≥ P。y 连续，64 位全局编号 i Ny+j。32 位本地下标先 owned 后 ghost，物理域外返回 -1。调用者在同一 communicator 上使用一致参数和调用顺序。
- [cut.hpp](include/dgcpp/cut.hpp) 按 φ=ax+by−c<0 截取流体。法向 (a,b)/√(a²+b²) 指向非流体。边界恰与网格线重合时只在流体侧记一次 wall，对应背景面开口为零。仅顶点相切不产生非零墙面。fraction 为无量纲面积比，质心、线段中点和长度均为物理量。
- 单元分类和稳定压缩用 Kokkos parallel_for/parallel_scan。当前保留每单元几何记录，cutIds 与 regularIds 只枚举 owned 单元。后续大网格应把切割专有数据移到紧凑存储。当前一条直线每个背景面至多一个开口，中点积分仅对一次多项式精确。
- 内面由负轴侧单元提供规范几何。MPI 交换一层列，使用主机缓冲和阻塞 Sendrecv，保留 tag 41、42，按字节传输要求各进程 ABI 相同。先交换再规范化 owned 面。ghost 用于邻居信息，不能重复计入全局面积。后续将几何准备与异步场交换分离。
- [mesh_test.cpp](tests/mesh_test.cpp) 覆盖全满、全空、斜切、互补半平面、贴边、极小三角形、非均分分区和双单元线性场积分。逐单元检查 ∮ n ds = 0 与 ∮ xᵢ nᵢ ds = A（固定 i，不求和）。两单元算例在单进程为本地面，在双进程为分区面。

## 求解器边界

网格头文件不依赖 Ginkgo。显式 DG 直接计算残差。未来隐式矩阵自由算子由 Kokkos 实现 y=J(u)x，适配 Ginkgo LinOp，Krylov 与预条件器由 Ginkgo 管理。允许低阶或近似块单独组装。参考 shonflow-solver/linearSystem/ginkgo/include/ginkgoTypes.hpp 的 executor 与 array::view 方式。只有执行空间、设备、标量、步长和索引均兼容时才借用内存，适配对象需保留 Kokkos View 至异步使用结束。切换执行队列要有明确同步。现阶段仅预留可选链接目标 dgcpp_linear。

## 后续验收

接入 BoSSS 参考快照和圆形界面，高阶积分规则要单独验证矩精度。随后扩展三维、GPU、非阻塞 halo 与小单元聚合。目前没有 DG 残差、线性求解或性能结论。
