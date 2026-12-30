cmake_minimum_required(VERSION 3.20)
project(kvcache VERSION 0.5.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(KVCACHE_BUILD_TESTS "Build kvcache unit and integration tests" ON)
option(KVCACHE_BUILD_BENCHMARKS "Build kvcache benchmarks" ON)
option(KVCACHE_ENABLE_FSTORE "Enable native FStore Blob/FMeta backend" OFF)
option(KVCACHE_ENABLE_IO_URING "Enable Linux io_uring for L2 NVMe engine" OFF)
option(KVCACHE_ENABLE_CUDA "Enable CUDA pinned host memory & stream transfer" OFF)
option(KVCACHE_ENABLE_RDMA "Enable RDMA Verbs P2P transport" OFF)
option(KVCACHE_BUILD_PYBIND "Build pybind11 zero-copy Python extension" OFF)

find_package(Threads REQUIRED)

set(KVCACHE_SOURCES
    src/common/crc32c.cpp
    src/common/hash.cpp
    src/common/circuit_breaker.cpp
    src/common/metrics.cpp
    src/common/system_info.cpp
    src/codec/kv_codec.cpp
    src/transfer/transfer_engine.cpp
    src/memory/slab_pool.cpp
    src/memory/memory_tier.cpp
    src/memory/shm_slab_pool.cpp
    src/nvme/dir_nvme_engine.cpp
    src/nvme/log_segment_nvme_engine.cpp
    src/backend/memory_backend.cpp
    src/backend/fstore_blob_backend.cpp
    src/backend/s3_backend.cpp
    src/backend/composite_backend.cpp
    src/distributed/cluster_directory.cpp
    src/distributed/master_coordinator.cpp
    src/distributed/directory_server.cpp
    src/distributed/http_cluster_directory.cpp
    src/distributed/p2p_transport.cpp
    src/distributed/rdma_transport.cpp
    src/core/kvcache_engine.cpp
    src/core/client.cpp
)

add_library(kvcache STATIC ${KVCACHE_SOURCES})
target_include_directories(kvcache
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(kvcache PUBLIC Threads::Threads ${CMAKE_DL_LIBS})

if(KVCACHE_ENABLE_FSTORE)
    target_compile_definitions(kvcache PUBLIC KVCACHE_HAS_FSTORE=1)
    if(DEFINED FSTORE_SOURCE_DIR AND DEFINED FSTORE_BUILD_DIR)
        target_include_directories(kvcache PRIVATE "${FSTORE_SOURCE_DIR}/src")
        target_link_directories(kvcache PRIVATE "${FSTORE_BUILD_DIR}")
    endif()
endif()

if(KVCACHE_ENABLE_IO_URING)
    target_compile_definitions(kvcache PUBLIC KVCACHE_HAS_IO_URING=1)
    target_link_libraries(kvcache PUBLIC uring)
endif()

if(KVCACHE_ENABLE_CUDA)
    target_compile_definitions(kvcache PUBLIC KVCACHE_HAS_CUDA=1)
endif()

if(KVCACHE_ENABLE_RDMA)
    target_compile_definitions(kvcache PUBLIC KVCACHE_HAS_RDMA=1)
endif()

add_library(kvcache_c SHARED src/capi/kvcache_c.cpp)
target_link_libraries(kvcache_c PRIVATE kvcache)
target_include_directories(kvcache_c PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)

add_executable(kvcache_master src/master/kvcache_master.cpp)
target_link_libraries(kvcache_master PRIVATE kvcache)

add_executable(kvcache_cli src/cli/kvcache_cli.cpp)
target_link_libraries(kvcache_cli PRIVATE kvcache)

if(KVCACHE_BUILD_PYBIND)
    find_package(pybind11 REQUIRED)
    pybind11_add_module(_kvcache_ext bindings/python/pybind_kvcache.cpp)
    target_link_libraries(_kvcache_ext PRIVATE kvcache)
endif()

if(KVCACHE_BUILD_TESTS)
    enable_testing()
    add_executable(kvcache_test tests/kvcache_test.cpp)
    target_link_libraries(kvcache_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_unit_test COMMAND kvcache_test)

    add_executable(kvcache_fault_test tests/kvcache_fault_concurrency_test.cpp)
    target_link_libraries(kvcache_fault_test PRIVATE kvcache)
    add_test(NAME kvcache_fault_concurrency_test COMMAND kvcache_fault_test)

    add_executable(kvcache_e2e_test tests/kvcache_e2e_test.cpp)
    target_link_libraries(kvcache_e2e_test PRIVATE kvcache)
    add_test(NAME kvcache_e2e_test COMMAND kvcache_e2e_test)

    add_executable(kvcache_v2_test tests/kvcache_v2_features_test.cpp)
    target_link_libraries(kvcache_v2_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_v2_features_test COMMAND kvcache_v2_test)

    add_executable(kvcache_dist_e2e_test tests/kvcache_distributed_e2e_test.cpp)
    target_link_libraries(kvcache_dist_e2e_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_distributed_e2e_test COMMAND kvcache_dist_e2e_test)

    add_executable(kvcache_gaps_test tests/kvcache_client_and_gaps_test.cpp)
    target_link_libraries(kvcache_gaps_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_client_and_gaps_test COMMAND kvcache_gaps_test)

    add_executable(kvcache_v3_test tests/kvcache_v3_iteration_test.cpp)
    target_link_libraries(kvcache_v3_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_v3_iteration_test COMMAND kvcache_v3_test)

    add_executable(kvcache_v4_test tests/kvcache_v4_mooncake_parity_test.cpp)
    target_link_libraries(kvcache_v4_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_v4_mooncake_parity_test COMMAND kvcache_v4_test)

    add_executable(kvcache_v5_test tests/kvcache_v5_sharded_scale_test.cpp)
    target_link_libraries(kvcache_v5_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_v5_sharded_scale_test COMMAND kvcache_v5_test)

    add_executable(kvcache_fuzz_stress_test tests/kvcache_regression_fuzz_stress_test.cpp)
    target_link_libraries(kvcache_fuzz_stress_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_regression_fuzz_stress_test COMMAND kvcache_fuzz_stress_test)

    add_executable(kvcache_prod_scenarios_test tests/kvcache_production_scenarios_test.cpp)
    target_link_libraries(kvcache_prod_scenarios_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_production_scenarios_test COMMAND kvcache_prod_scenarios_test)

    add_executable(kvcache_v6_test tests/kvcache_v6_mainstream_gaps_test.cpp)
    target_link_libraries(kvcache_v6_test PRIVATE kvcache kvcache_c)
    add_test(NAME kvcache_v6_mainstream_gaps_test COMMAND kvcache_v6_test)
endif()

if(KVCACHE_BUILD_BENCHMARKS)
    add_executable(kvcache_bench benchmarks/kvcache_bench.cpp)
    target_link_libraries(kvcache_bench PRIVATE kvcache)
endif()
