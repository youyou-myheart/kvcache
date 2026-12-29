# Go SDK for `libkvcache`

基于 `libkvcache_c` 稳定 C ABI 的极简 Go CGO 客户端，便于 `fos`、`vecdb` 或 Go 推理网关直接复用宿主机的内存、NVMe 与分布式 P2P 缓存。

## 使用示例

```go
package main

import (
	"fmt"
	"log"

	kvcache "github.com/youyou-myheart/kvcache/bindings/go"
)

func main() {
	cli, err := kvcache.Open("memory=auto:20%;disks=/tmp/nvme0;remote=memory://256MiB")
	if err != nil {
		log.Fatal(err)
	}
	defer cli.Close()

	if err := cli.Put("prompt:block:0", []byte("kv_tensor_payload")); err != nil {
		log.Fatal(err)
	}
	_ = cli.Flush(3000)

	data, tier, err := cli.Get("prompt:block:0", 1<<20)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("hit tier=%d len=%d\n", tier, len(data))
}
```

运行时需将 `build/` 加入动态库搜索路径（Linux: `LD_LIBRARY_PATH`，macOS: `DYLD_LIBRARY_PATH`）。
