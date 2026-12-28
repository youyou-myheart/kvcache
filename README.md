# `kvcache` — Multi-Tier KVCache Library

面向大模型推理场景（Prefix Caching、Prefill/Decode 分离、长上下文与 Agent 复用）的嵌入式多级 KVCache C++20 核心库（`libkvcache`），统一管理 **SDK 内存（L1）**、**本地 NVMe（L2）** 与 **远端共享后端（L3：FStore Blob / S3 对象存储）**。

## 核心特性

- **嵌入式库优先（Library-First）**：无强依赖守护进程，提供 C++20 原生 API、稳定 C ABI（`libkvcache_c`）与 Python/PyTorch 零拷贝绑定示例。
- **不可变内容寻址（Content-Addressed WORM）**：基于 `model_id + kv_layout + layer_group + parent_hash + tokens` 生成 256-bit `BlockKey`，天然无失效风暴、支持跨请求/跨节点去重与前缀链短路匹配（`MatchPrefix`）。
- **L1 SDK 内存层（`MemoryTier`）**：4 KiB 对齐 Slab 内存池（预留 `cudaHostRegister` 锁页 / RDMA MR / `io_uring` / SHM 字段）、64 分片并发索引、引用计数 Pin 保护、S3-FIFO 抗扫描淘汰。
- **L2 本地 NVMe 层（`NvmeTier`）**：
  - `LogSegmentNvmeEngine`：预分配大文件 Log-Structured Segment 轮转存储 + `O_DIRECT` + 紧凑内存索引 + CRC32C 端到端校验 + 崩溃安全恢复。
  - `DirFileNvmeEngine`：原子 `tmp+rename` 文件目录模式（轻量/跨平台调试）。
- **L3 插件化远端共享后端（`IStorageBackend` SPI）**：
  - `FStoreBlobBackend`：直连 [FStore](https://github.com/youyou-myheart/FStore) `SpaceClient`（Open Chunk 聚合打包 + Freeze 只读直读 + Coalesced Read）+ `meta::DistributedClient`（`allow_stale` 分片索引）。
  - `ObjectStoreBackend`：对接 S3 兼容对象存储（如 `fos` / AWS S3 / MinIO，支持 Direct Object 与 Packed Range Read）。
  - `CompositeBackend`：支持 L3 内多后端分级编排（如 L3a FStore Blob 热共享池 + L3b S3/fos 冷归档池）。
- **推理热路径零阻塞与故障熔断**：`BatchPut` 写入 L1 即返回，后台有界队列异步刷盘/上传，队列满支持优雅丢弃（Drop-on-Full），后端异常自动熔断（Circuit Breaker），CRC32C 校验失败自动退化为 Cache Miss。

## 目录结构

```text
kvcache/
├── CMakeLists.txt           # 标准 CMake 构建（支持开启 FStore/FFS/S3/io_uring/CUDA）
├── Makefile                 # 零依赖快速构建与测试入口（macOS / Linux）
├── docs/
│   └── architecture.md      # 详细系统架构设计文档
├── include/kvcache/         # 公开 C++20 头文件与 C ABI 头文件 (kvcache_c.h)
├── src/
│   ├── common/              # Status, Hash, CRC32C, CircuitBreaker, Metrics
│   ├── memory/              # AlignedSlabPool, L1 MemoryTier (64-shard S3-FIFO + Pin)
│   ├── nvme/                # LogSegmentNvmeEngine, DirFileNvmeEngine
│   ├── backend/             # Memory, FStoreBlob, FFS, ObjectStore(S3), Composite
│   ├── core/                # KVCacheEngine, Singleflight, AsyncFlusher, Prefetcher
│   └── capi/                # libkvcache_c 稳定 C ABI 实现
├── bindings/python/         # Python ctypes / PyTorch 零拷贝适配示例
├── tests/                   # 单元测试、并发测试、故障注入与端到端测试
└── benchmarks/              # 多级缓存吞吐与延迟压测工具 (kvcache_bench)
```

## 快速构建、测试与四层准入验收

### 1. 一键运行全套测试与准入验收（macOS / Linux）

```sh
# 单元测试 + 故障并发 + 端到端 + Python C-ABI（输出 JUnit XML）
python3 -B tools/run_tests.py --suite all

# 性能准入门禁（多轮中位数 SLA 校验）
python3 -B tools/run_tests.py --suite gate --gate-rounds 3

# 一键四层准入验收编排（Release + 性能门禁 + ASan/UBSan + TSan）
python3 -B tools/run_acceptance.py --output /tmp/kvcache-acceptance-run1
```

### 2. 使用 Makefile（零外部依赖）

```sh
make test
make bench
```

### 使用 CMake（Linux / 集成 FStore / FFS）

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DKVCACHE_ENABLE_FSTORE=OFF \
  -DKVCACHE_ENABLE_FFS=OFF \
  -DKVCACHE_ENABLE_S3=OFF
cmake --build build -j
ctest --test-dir build --output-on-failure
```

开启 FStore 真实底座集成：

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DKVCACHE_ENABLE_FSTORE=ON \
  -DFSTORE_SOURCE_DIR=/path/to/FStore \
  -DFSTORE_BUILD_DIR=/path/to/FStore/build
cmake --build build -j
```

## 设计文档

完整设计方案见 [docs/architecture.md](docs/architecture.md)。
