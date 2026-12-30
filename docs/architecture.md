# `kvcache` 多级 KVCache 库架构设计方案

## 1. 设计背景与核心定位

面向大模型推理场景（Prefill/Decode 分离、长上下文 Prefix Caching、多轮对话与 Agent 复用），设计一个 **嵌入式、高性能、多级存储的 KVCache 库（`libkvcache`）**，统一管理：
- **本地层**：SDK 进程内/同机共享内存（L1 DRAM / Pinned Host Memory）与本地 NVMe（L2 Local NVMe）
- **远端共享后端层（L3）**：统一插件化对接 **FStore 原生 Blob**（高吞吐 Chunk + FMeta 分布式 KV）以及 **对象存储**（S3 兼容，如 `fos` / AWS S3 / MinIO）

### 核心设计原则

1. **Library-First（无强依赖守护进程）**：作为 C++20 核心库（`libkvcache.a/.so`）直接嵌入推理引擎（vLLM / SGLang / TensorRT-LLM / 自研引擎），同时提供稳定 C ABI（`libkvcache_c.so`）和 Python / PyTorch 零拷贝绑定。
2. **与 FStore / FFS 技术栈同源对齐**：对齐 FStore（C++20 `async::Task`、`butil::IOBuf`、`SpaceClient`、`meta::DistributedClient`）与 FFS（`BufferBacking` / `IBufferPool`、USRBIO 共享内存思想）的核心抽象，同时保证无外部依赖即可运行纯内存/本地 NVMe 单测。
3. **不可变内容寻址（Immutable Content-Addressed Block）**：所有缓存块一经写入即不可变，彻底消除跨层/跨节点一致性失效风暴，天然支持去重、零锁读、安全异步降冷。
4. **推理热路径零阻塞 & Best-Effort 容错**：KVCache 是加速层而非真值存储（丢失/损坏仅退化为重算 Prefill）。所有写盘、刷远端、校验失败、后端抖动均不得阻塞推理主路径，更不允许因缓存反压导致 OOM 或服务雪崩。

---

## 2. 总体分层架构

```mermaid
flowchart TD
    Engine["推理引擎 (vLLM / SGLang / PyTorch / C++ Engine)"]
    API["KVCache SDK API<br/>C++20 Async / C ABI / Python Zero-Copy"]
    Coord["Tiered Cache Coordinator<br/>Prefix Match · Admission · Eviction · Singleflight · Prefetch"]

    subgraph Local["本地高速层 (SDK 管理)"]
        L1["L1: SDK 内存池 (DRAM / Pinned Host Memory)<br/>固定 Slab · 64 分片索引 · Pin/RefCount · 可选 SHM 同机共享"]
        L2["L2: 本地 NVMe 引擎<br/>Log-Structured Segment Store (O_DIRECT + io_uring) / 目录兼容模式"]
    end

    SPI["IStorageBackend 统一插件接口 (L3 SPI)<br/>BatchExists · BatchGet · BatchPut · Delete · Capabilities"]

    subgraph Remote["L3: 远端共享存储后端 (可单选或分级组合)"]
        BLOB["FStoreBlobBackend<br/>SpaceClient (Chunk Packing + Freeze) + FMeta 索引"]
        OBJ["ObjectStoreBackend<br/>S3 / fos (Direct Object & Packed Range Read)"]
    end

    Engine --> API --> Coord
    Coord --> L1
    Coord --> L2
    Coord --> SPI
    L1 -.->|"Write-Behind / Evict Spill"| L2
    L2 -.->|"Async Flush / Cold Tiering"| SPI
    SPI --> BLOB
    SPI --> OBJ
```

---

## 3. 数据模型与 Key 设计

- **256-bit 定长 `BlockKey`**：由 `(namespace_id, model_id, kv_layout_sig, layer_group_id, parent_block_key, token_ids[])` 链式哈希生成，支持 Full-Layer（全层聚合）与 Layer-Wise（逐层）两种粒度。
- **零拷贝 `BufferHandle`**：封装 4 KiB 对齐 Slab 内存，带有 `cuda_pinned`、`rdma_lkey/rkey`、`io_uring_buf_id`、`shm_fd` 扩展字段与原子引用计数 Pin 保护。

---

## 4. 存储分层设计

### L1：SDK 内存管理层（`MemoryTier`）
- 预分配对齐 Slab 池，消除运行期堆碎片；
- 64 分片并发索引，Pin/Unpin 保护在途 DMA 与后台刷盘；
- **S3-FIFO 抗扫描淘汰**：新块先入 Probation 队列，再次命中才晋升 Main 队列，防止一次性长 Prompt 冲刷热点前缀。

### L2：本地 NVMe 层（`NvmeTier`）
- **LogSegmentNvmeEngine**：预分配大文件划分固定 Segment，顺序追加写 + 紧凑内存索引 + FIFO/Reinsertion 轮转回收 + CRC32C 端到端校验 + 重启扫描恢复；
- **DirFileNvmeEngine**：原子 `tmp+rename` 目录存储，用于开发调试或轻量目录挂载场景。

### L3：远端共享后端层（`IStorageBackend` SPI）
- **FStoreBlobBackend**：通过 `SpaceClient` 将多个 KV Block 打包顺序追加写入 `Open Chunk`，写满/超时 `FreezeChunk`，元数据批量写入 `meta::DistributedClient`（读开启 `allow_stale=true`），支持同 Chunk 偏移合并读（Coalesced Read）与按时间片整块 GC；
- **ObjectStoreBackend**：支持 S3 / `fos` 的 Direct Object 与 Packed Range Read 两种模式；
- **CompositeBackend**：支持多后端按优先级分层编排（L3a 热共享 + L3b 冷归档）。

---

## 5. 核心调度与容错机制

- **前缀短路匹配（`MatchPrefix`）**：按 L1 → L2 → L3 逐层过滤，遇首个 Miss 立即截断，结合负缓存防止高频未命中穿透。
- **Singleflight 并发合并**：同进程内多请求并发拉取同一 Block 仅触发一次底层 I/O。
- **热路径零阻塞写入与背压丢弃**：写入 L1 立即返回；后台有界队列异步刷盘与上传，队列满自动丢弃并记指标。
- **熔断器与 CRC32C**：后端连续异常自动触发熔断旁路，读取校验失败自动清脏并退化为 Cache Miss。

---

## 6. 性能基线与验收报告

完整实测吞吐、P50/P99 尾延迟、16KiB～1MiB 多模型块尺寸性能矩阵、量化/异步流水线 A/B 加速比与四层准入验收结果见 [docs/performance_benchmark.md](performance_benchmark.md)。
