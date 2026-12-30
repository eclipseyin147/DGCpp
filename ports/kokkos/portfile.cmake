set(VCPKG_LIBRARY_LINKAGE static)
vcpkg_download_distfile(archive
    URLS "https://codeload.github.com/kokkos/kokkos/tar.gz/refs/tags/4.7.01"
    FILENAME "kokkos-4.7.01.tar.gz"
    SHA512 a37bc0f2f428d26cc18872c3241c1f5929fcf982d3ee3e29e1acc0c0bab7531463769adff56bdcea4995350d7b6999b97c0fe77757a970699401f46ed2c48141)
vcpkg_extract_source_archive(src ARCHIVE "${archive}")
vcpkg_check_features(OUT_FEATURE_OPTIONS opts FEATURES openmp Kokkos_ENABLE_OPENMP)
if("openmp" IN_LIST FEATURES AND VCPKG_TARGET_IS_WINDOWS)
    list(APPEND opts "-DOpenMP_CXX_FLAGS=-openmp:llvm" "-DOpenMP_CXX_LIB_NAMES:STRING=" "-DOpenMP_CXX_SPEC_DATE=201511")
endif()
if("cuda" IN_LIST FEATURES)
    vcpkg_find_cuda(OUT_CUDA_TOOLKIT_ROOT cuda_root)
    list(APPEND opts -DKokkos_ENABLE_CUDA=ON -DKokkos_ENABLE_CUDA_LAMBDA=ON
        -DKokkos_ENABLE_COMPILE_AS_CMAKE_LANGUAGE=ON -DKokkos_ARCH_AMPERE86=ON
        "-DCMAKE_CUDA_COMPILER=${cuda_root}/bin/nvcc${VCPKG_HOST_EXECUTABLE_SUFFIX}")
endif()
vcpkg_cmake_configure(SOURCE_PATH "${src}" OPTIONS
    -DKokkos_ENABLE_TESTS=OFF -DKokkos_ENABLE_SERIAL=ON ${opts})
vcpkg_cmake_install()
vcpkg_cmake_config_fixup(PACKAGE_NAME Kokkos CONFIG_PATH lib/cmake/Kokkos)
file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/include" "${CURRENT_PACKAGES_DIR}/debug/bin" "${CURRENT_PACKAGES_DIR}/bin")
vcpkg_install_copyright(FILE_LIST "${src}/LICENSE")
file(REMOVE_RECURSE "${CURRENT_PACKAGES_DIR}/debug/share")

