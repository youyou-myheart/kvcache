CXX ?= c++
CXXFLAGS ?= -std=c++20 -O2 -Wall -Wextra -Wpedantic -pthread -fPIC -Iinclude -Isrc
LDFLAGS ?= -pthread

BUILD_DIR := build

LIB_SRCS := \
	src/common/crc32c.cpp \
	src/common/hash.cpp \
	src/common/circuit_breaker.cpp \
	src/common/metrics.cpp \
	src/common/system_info.cpp \
	src/codec/kv_codec.cpp \
	src/transfer/transfer_engine.cpp \
	src/memory/slab_pool.cpp \
	src/memory/memory_tier.cpp \
	src/memory/shm_slab_pool.cpp \
	src/nvme/dir_nvme_engine.cpp \
	src/nvme/log_segment_nvme_engine.cpp \
	src/backend/memory_backend.cpp \
	src/backend/fstore_blob_backend.cpp \
	src/backend/s3_backend.cpp \
	src/backend/composite_backend.cpp \
	src/distributed/cluster_directory.cpp \
	src/distributed/master_coordinator.cpp \
	src/distributed/directory_server.cpp \
	src/distributed/http_cluster_directory.cpp \
	src/distributed/p2p_transport.cpp \
	src/distributed/rdma_transport.cpp \
	src/core/kvcache_engine.cpp \
	src/core/client.cpp

CAPI_SRCS := src/capi/kvcache_c.cpp

LIB_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/obj/%.o,$(LIB_SRCS))
CAPI_OBJS := $(patsubst src/%.cpp,$(BUILD_DIR)/obj/%.o,$(CAPI_SRCS))
ALL_DEPS := $(LIB_OBJS:.o=.d) $(CAPI_OBJS:.o=.d)

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  SHARED_EXT := dylib
  SHARED_FLAGS := -dynamiclib
  DL_LIBS :=
else
  SHARED_EXT := so
  SHARED_FLAGS := -shared
  DL_LIBS := -ldl
endif

LIB_STATIC := $(BUILD_DIR)/libkvcache.a
LIB_CAPI := $(BUILD_DIR)/libkvcache_c.$(SHARED_EXT)
MASTER_BIN := $(BUILD_DIR)/kvcache_master
CLI_BIN := $(BUILD_DIR)/kvcache_cli
TEST_BIN := $(BUILD_DIR)/kvcache_test
FAULT_BIN := $(BUILD_DIR)/kvcache_fault_test
E2E_BIN := $(BUILD_DIR)/kvcache_e2e_test
V2_BIN := $(BUILD_DIR)/kvcache_v2_test
DIST_BIN := $(BUILD_DIR)/kvcache_dist_e2e_test
GAPS_BIN := $(BUILD_DIR)/kvcache_gaps_test
V3_BIN := $(BUILD_DIR)/kvcache_v3_test
V4_BIN := $(BUILD_DIR)/kvcache_v4_test
V5_BIN := $(BUILD_DIR)/kvcache_v5_test
FUZZ_BIN := $(BUILD_DIR)/kvcache_fuzz_stress_test
PROD_BIN := $(BUILD_DIR)/kvcache_prod_scenarios_test
V6_BIN := $(BUILD_DIR)/kvcache_v6_test
BENCH_BIN := $(BUILD_DIR)/kvcache_bench

.PHONY: all test bench clean

all: $(LIB_STATIC) $(LIB_CAPI) $(MASTER_BIN) $(CLI_BIN) $(TEST_BIN) $(FAULT_BIN) $(E2E_BIN) $(V2_BIN) $(DIST_BIN) $(GAPS_BIN) $(V3_BIN) $(V4_BIN) $(V5_BIN) $(FUZZ_BIN) $(PROD_BIN) $(V6_BIN) $(BENCH_BIN)

$(BUILD_DIR)/obj/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -MMD -MP -c $< -o $@

-include $(ALL_DEPS)

$(LIB_STATIC): $(LIB_OBJS)
	@mkdir -p $(dir $@)
	ar rcs $@ $^

$(LIB_CAPI): $(CAPI_OBJS) $(LIB_STATIC)
	$(CXX) $(SHARED_FLAGS) $(CXXFLAGS) -o $@ $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(MASTER_BIN): src/master/kvcache_master.cpp $(LIB_STATIC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ src/master/kvcache_master.cpp $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(CLI_BIN): src/cli/kvcache_cli.cpp $(LIB_STATIC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ src/cli/kvcache_cli.cpp $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(TEST_BIN): tests/kvcache_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(FAULT_BIN): tests/kvcache_fault_concurrency_test.cpp $(LIB_STATIC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_fault_concurrency_test.cpp $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(E2E_BIN): tests/kvcache_e2e_test.cpp $(LIB_STATIC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_e2e_test.cpp $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(V2_BIN): tests/kvcache_v2_features_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_v2_features_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(DIST_BIN): tests/kvcache_distributed_e2e_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_distributed_e2e_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(GAPS_BIN): tests/kvcache_client_and_gaps_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_client_and_gaps_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(V3_BIN): tests/kvcache_v3_iteration_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_v3_iteration_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(V4_BIN): tests/kvcache_v4_mooncake_parity_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_v4_mooncake_parity_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(V5_BIN): tests/kvcache_v5_sharded_scale_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_v5_sharded_scale_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(FUZZ_BIN): tests/kvcache_regression_fuzz_stress_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_regression_fuzz_stress_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(PROD_BIN): tests/kvcache_production_scenarios_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_production_scenarios_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(V6_BIN): tests/kvcache_v6_mainstream_gaps_test.cpp $(LIB_STATIC) $(CAPI_OBJS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ tests/kvcache_v6_mainstream_gaps_test.cpp $(CAPI_OBJS) $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

$(BENCH_BIN): benchmarks/kvcache_bench.cpp $(LIB_STATIC)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -o $@ benchmarks/kvcache_bench.cpp $(LIB_STATIC) $(LDFLAGS) $(DL_LIBS)

test: $(TEST_BIN) $(FAULT_BIN) $(E2E_BIN) $(V2_BIN) $(DIST_BIN) $(GAPS_BIN) $(V3_BIN) $(V4_BIN) $(V5_BIN) $(FUZZ_BIN) $(PROD_BIN) $(V6_BIN)
	./$(TEST_BIN)
	./$(FAULT_BIN)
	./$(E2E_BIN)
	./$(V2_BIN)
	./$(DIST_BIN)
	./$(GAPS_BIN)
	./$(V3_BIN)
	./$(V4_BIN)
	./$(V5_BIN)
	./$(FUZZ_BIN)
	./$(PROD_BIN)
	./$(V6_BIN)

bench: $(BENCH_BIN)
	./$(BENCH_BIN)

clean:
	rm -rf $(BUILD_DIR)
