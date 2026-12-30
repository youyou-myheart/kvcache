# `kvcache` — Multi-Tier KVCache Library

面向大模型推理场景（Prefix Caching、Prefill/Decode 分离、长上下文与 Agent 复用）的嵌入式多级 KVCache C++20 核心库（`libkvcache`），统一管理 **SDK 内存（L1）**、**本地 NVMe（L2）** 与 **远端共享后端（L3：FStore Blob / S3 对象存储）**。

## 核心特性

- **嵌入式库优先（Library-First）**：无强依赖守护进程，提供 C++20 原生 API、稳定 C ABI（`libkvcache_c`）与 Python/PyTorch 零拷贝绑定示例。
- **不可变内容寻址（Content-Addressed WORM）**：基于 `model_id + kv_layout + layer_group + parent_hash + tokens` 生成 256-bit `BlockKey`，天然无失效风暴、支持跨请求/跨节点去重与前缀链短路匹配（`MatchPrefix`）。
- **L1 SDK 内存层（`MemoryTier` & `ShmMemoryTier`）**：4 KiB 对齐 Slab 内存池（支持 `cudaHostAlloc` 锁页 / RDMA MR / `io_uring` 预留字段）、64 分片并发索引、引用计数 Pin 保护、S3-FIFO 抗扫描淘汰；支持同机多卡/多进程 POSIX 共享内存 L1 池（`shm_name`）。
- **L2 本地 NVMe 层（`NvmeTier`）**：
  - `LogSegmentNvmeEngine`：多盘条带分片（`dir_paths`）+ 4KiB 扇区对齐 `O_DIRECT` / `F_NOCACHE` 内核页缓存旁路（`direct_io=true`）+ Linux 零外部依赖原生 `io_uring` 批量提交队列 + 热点块 Re-insertion 回填 + CRC32C 校验与坏块自动摘除回源自愈。
  - `DirFileNvmeEngine`：原子 `tmp+rename` 文件目录模式（轻量/跨平台调试）。
- **L3 插件化远端共享后端（`IStorageBackend` SPI）**：
  - `FStoreBlobBackend`：直连 [FStore](https://github.com/youyou-myheart/FStore) `SpaceClient`（Open Chunk 聚合打包 + Freeze 只读直读 + Coalesced Read + 时间片 TTL GC）+ `meta::DistributedClient`（`allow_stale` 分片索引）。
  - `ObjectStoreBackend`：内置零依赖 HTTP/1.1 + AWS SigV4 客户端，支持 Direct Object 与 Packed Coalesced Range Read（HTTP 206），无缝对接 `fos-gateway` / AWS S3 / MinIO。
  - `CompositeBackend`：支持 L3 内多后端分级编排（如 L3a FStore Blob 热共享池 + L3b S3/fos 冷归档池 + 回源晋升）。
- **分布式协同、算法感知压缩与推理引擎生态**：
  - **千节点级一致性哈希多分片控制面 + FStore KV/FHA 强一致选主防脑裂 + 前缀段 32x~128x 元数据压缩**：
  - 协调服务 `kvcache_master`（64 分片 `std::shared_mutex` + 紧凑 32-bit 节点槽位驻留 `CompactReplicaLoc` + 插件化 `IMasterCoordinator` 支持 **`fstore-kv://` (`FMeta Lease + CAS`) 与 `fstore-fha://` (`5-Voter FHA Metaspace Express Lane`) 强一致选主、纳秒级本地租约时间窗 Fencing、`HTTP 307` 重定向与备节点自动增量反熵追平**）+ `HttpClusterDirectory`（支持客户端免配 IP 直连 `master=fstore-kv://...` / `fstore-fha://...` 自动发现全部分片主节点与在线扩分片 `config_epoch` 热加载）：支持单 RPC 批量块注册、Merkle 连续前缀段聚合注册（`PutPrefixSegment / GetPrefixSegment`）及全局 Cache-Aware 路由。
  - **RDMA Verbs (`libibverbs`) & 多流 TCP 数据面**：`AlignedSlabPool` 物理页级 MR 预注册缓存（零热路径 `ibv_reg_mr` 开销），Linux 下自动动态探测 `libibverbs.so.1` 网卡并支持单边 `RDMA READ / WRITE`（无硬件 RDMA 时无缝回退至 MR 边界校验 Soft-RDMA 或 4 流并行 TCP `KVP4`）。
  - **P/D 分离（Prefill-Decode Disaggregation）直推与零分配逐层流式传输**：支持 Prefill 向 Decode 节点直接批量推送（`PushToPeer / BatchPushToPeer`），以及 Decode 预注册目标显存/内存窗口（`PrepareReceiveTarget` → `WriteToPeerTargetAsync`）实现计算与单边跨机写入重叠。
  - **PyTorch `Tensor.data_ptr()` 原生分页零拷贝、逐层异步预取与新一代量化/混合架构**：
    - `PagedTransferEngine` 直接绑定 vLLM / SGLang 非连续 PagedAttention 物理页基地址，内置有界 C++ 异步拉取线程池（`BatchGetAsync` / `kvcache_async_req_t` / Python `AsyncLoadHandle`），实现第 $L$ 层 GPU 计算与第 $L+1$ 层后台 DMA 加载重叠。
    - `KvCodec` 支持 `LZ-Fast` 无损、对称 `INT8`、**OCP `FP8 (E4M3)`** 与 **KIVI 2D `Asymmetric INT4`（Per-Channel K 离群值隔离 / Per-Token V，~6.4x 压缩率）**。
    - 原生支持 **位置解耦 RAG Chunk 任意乱序复用 + RoPE 旋转重编码（`ComputeChunkBlockKey` + `RopePositionConverter`）**，以及 **Hybrid Mamba/Linear-Attention 循环状态 + Sliding-Window Attention (SWA) 联合原子检查点恢复（`PutHybridCheckpoint / RestoreHybridCheckpoint`）**。
- **可观测、冷启动预热与运维工具链**：
  - 客户端内嵌 HTTP Admin/Metrics 服务（`metrics_listen=0.0.0.0:9201`，暴露 `/healthz`、`/metrics` Prometheus 抓取端点与 `/v1/resources` 实时配额 JSON）。
  - 显式 L1 内存锁死保护（`Pin / Unpin`）、在线内存弹性扩缩容（`ResizeMemory`）与离线 `.kvpack` 快照导出/冷启动预热（`ExportPack / WarmupFromPack`）。
  - 统一运维命令行 `kvcache_cli` 与本地双主备 HA Onebox 编排脚本 `tools/onebox.py`。
  - 多语言绑定：Zero-Copy C ABI、`pybind11`、Python（含 vLLM V1 Connector & SGLang HiCache）以及 [Go CGO SDK](bindings/go/README.md)。
- **推理热路径零阻塞与故障熔断**：`BatchPut` 写入 L1 即返回，后台有界队列异步刷盘/上传，队列满支持优雅丢弃（Drop-on-Full），后端异常自动熔断（Circuit Breaker），CRC32C 校验失败自动退化为 Cache Miss。

## 外部 SDK 3 行极简接入（自动接管本机内存与磁盘）

### C++20 极简门面（`kvcache::Client`）

```cpp
#include "kvcache/client.hpp"

// 1. 一行配置启动：自动探测本机物理内存、用 statvfs 探测磁盘剩余空间、加 flock 防多进程冲突，并自动拉起 P2P 加入集群
auto client = kvcache::Client::Open({
    .memory     = "auto:25%",                        // 或 "16GiB"
    .disks      = {"/nvme0/kvcache", "/nvme1/kv"},   // 自动启用多盘条带 LogSegment + 独占锁
    .disk_quota = "auto:50%",                        // 默认使用磁盘可用空间的 50%
    .remote     = "s3://127.0.0.1:9100/kvcache",     // 可选：s3:// 或 fstore://...
    .master     = "http://10.0.0.1:9200,http://10.0.0.2:9200", // 可选：主备 HA Master + 自动热点多副本扩散
}).value();

// 也支持单字符串 DSL 或零代码环境变量 KVCACHE_CONFIG 启动：
// auto client = kvcache::Client::OpenFromEnv().value();

// 2. 直接用业务字符串 Key 读写（无需手动计算 BlockKey 或管理 BufferHandle）
client->Put("req-42:blk-0", tensor_ptr, tensor_bytes);
auto bytes = client->Get("req-42:blk-0").value();
```

### C / Python 一行启动

```python
from kvcache_py import open_client

with open_client("memory=auto:20%;disks=/tmp/nvme0;remote=memory://256MiB") as cache:
    cache["session-1:blk-0"] = b"raw_kv_tensor_bytes..."
    data = cache["session-1:blk-0"]
```

## 目录结构

```text
kvcache/
├── CMakeLists.txt           # 标准 CMake 构建（支持开启 FStore/S3/io_uring/CUDA）
├── Makefile                 # 零依赖快速构建与测试入口（macOS / Linux）
├── docs/
│   ├── architecture.md          # 详细系统架构设计文档
│   └── performance_benchmark.md # 全链路性能基线、多模型矩阵与四层验收报告
├── include/kvcache/         # 公开 C++20 头文件与 C ABI 头文件 (kvcache_c.h)
├── src/
│   ├── common/              # Status, Hash, CRC32C, CircuitBreaker, Metrics
│   ├── memory/              # AlignedSlabPool, L1 MemoryTier / ShmMemoryTier (64-shard S3-FIFO + Pin)
│   ├── nvme/                # LogSegmentNvmeEngine, DirFileNvmeEngine
│   ├── backend/             # Memory, FStoreBlob, ObjectStore(S3), Composite
│   ├── distributed/         # Sharded DirectoryServer, HttpClusterDirectory, RdmaTransport, P2pTransport
│   ├── core/                # KVCacheEngine, Singleflight, AsyncFlusher, Prefetcher
│   └── capi/                # libkvcache_c 稳定 C ABI 实现
├── bindings/                # Python (ctypes/pybind11/vLLM/SGLang) 与 Go CGO SDK 绑定
├── tests/                   # 13 套单元测试、生产场景验收、差分混沌 Fuzz 与多语言 E2E 测试
└── benchmarks/              # 全链路吞吐/尾延迟(P50/P99)/8T Zipf/多模型矩阵压测与 16-SLA 准入门禁
```

## 快速构建、测试与四层准入验收

### 1. 一键运行全套回归与四层准入验收（macOS / Linux）

```sh
# 开发者日常 / pre-push 快速零警告回归（约 9s：增量 -Werror + 13 套并发 C++/Python/Go/生产场景/差分混沌 Fuzz + 16-SLA 性能校验）
python3 -B tools/run_regression.py --mode fast

# 同时输出多模型块尺寸性能矩阵（16KiB MLA / 64KiB 8B GQA / 256KiB 70B TP4 / 1MiB SuperBlk）并固化本机性能基线
python3 -B tools/run_regression.py --mode fast --bench-matrix --save-baseline

# 可选：安装本地 Git pre-push 自动回归拦截钩子
python3 -B tools/run_regression.py --install-git-hook

# 防抖重复压测（支持 --repeat N 与 --jobs 并行执行）
python3 -B tools/run_tests.py --suite fuzz --repeat 5 --werror

# 16 项全特性性能准入与基线退化比对门禁（多轮中位数 SLA + 尾延迟 P99 + 8 线程 Zipf 争用 + 相对基线漂移拦截）
python3 -B tools/run_tests.py --suite gate --gate-rounds 3

# 一键四层准入验收编排（Release -Werror 13 套 + 16-SLA 门禁 + 多模型块大小矩阵 + ASan/UBSan + TSan）
python3 -B tools/run_acceptance.py --output /tmp/kvcache-acceptance-run1
```

### 2. 使用 Makefile（零外部依赖）

```sh
make test
make bench
./build/kvcache_bench --matrix
```

### 使用 CMake（Linux / 集成 FStore）

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DKVCACHE_ENABLE_FSTORE=OFF \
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

## 设计与性能文档

- 系统架构设计方案：[docs/architecture.md](docs/architecture.md)
- 性能测试基线与四层准入报告：[docs/performance_benchmark.md](docs/performance_benchmark.md)
