package kvcache

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
)

func TestTurnkeyCrudTieringAndLargePayloadRetry(t *testing.T) {
	tmpDir := t.TempDir()
	nvmeDir := filepath.Join(tmpDir, "nvme0")
	fstoreDir := filepath.Join(tmpDir, "fstore")

	dsl := "memory=16MiB;disks=" + nvmeDir + ";disk_quota=8MiB;remote=fstore://" + fstoreDir + ";write_policy=sync"
	cli, err := Open(dsl)
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer cli.Close()

	// 1. Missing key must return ErrNotFound
	_, _, err = cli.Get("missing:key", 4096)
	if !errors.Is(err, ErrNotFound) {
		t.Fatalf("expected ErrNotFound, got %v", err)
	}

	// 2. Large payload (128 KiB) tested with small initial maxBytes (1 KiB) to verify auto-resize retry!
	payload := bytes.Repeat([]byte("GO_KVCACHE_REGRESSION_BLOCK_"), 4096) // 112 KiB
	if err := cli.Put("go:req-1:blk-0", payload); err != nil {
		t.Fatalf("Put failed: %v", err)
	}
	if err := cli.Flush(5000); err != nil {
		t.Fatalf("Flush failed: %v", err)
	}

	got, tier, err := cli.Get("go:req-1:blk-0", 1024)
	if err != nil {
		t.Fatalf("Get with auto-resize retry failed: %v", err)
	}
	if tier != TierL1Memory {
		t.Fatalf("expected TierL1Memory (%d), got %d", TierL1Memory, tier)
	}
	if !bytes.Equal(got, payload) {
		t.Fatalf("payload mismatch: got %d bytes, want %d bytes", len(got), len(payload))
	}

	st := cli.Stats()
	if st.L1Hits < 1 {
		t.Fatalf("expected L1Hits >= 1, got %+v", st)
	}
	prom := cli.ExportPrometheus()
	if !strings.Contains(prom, "kvcache_hits_total") {
		t.Fatalf("Prometheus output missing kvcache_hits_total: %s", prom)
	}

	// 3. Close and reopen against L2 NVMe dir to verify persistent crash/restart recovery from Go!
	cli.Close()
	reopened, err := Open("memory=16MiB;disks=" + nvmeDir + ";disk_quota=8MiB")
	if err != nil {
		t.Fatalf("Reopen failed: %v", err)
	}
	defer reopened.Close()

	got2, tier2, err := reopened.Get("go:req-1:blk-0", 4096)
	if err != nil {
		t.Fatalf("Reopened Get failed: %v", err)
	}
	if tier2 != TierL2Nvme {
		t.Fatalf("expected TierL2Nvme (%d) after restart, got %d", TierL2Nvme, tier2)
	}
	if !bytes.Equal(got2, payload) {
		t.Fatalf("recovered payload mismatch")
	}
}

func TestGoPdDisaggregationDirectPushOverRdmaTransport(t *testing.T) {
	// Also test KVCACHE_CONFIG env var opening path!
	os.Setenv("KVCACHE_CONFIG", "memory=16MiB;node_id=go-decode;transport=rdma")
	defer os.Unsetenv("KVCACHE_CONFIG")

	decode, err := Open("")
	if err != nil {
		t.Fatalf("Open decode from env failed: %v", err)
	}
	defer decode.Close()

	prefill, err := Open("memory=16MiB;node_id=go-prefill;transport=rdma")
	if err != nil {
		t.Fatalf("Open prefill failed: %v", err)
	}
	defer prefill.Close()

	decodeEp := decode.P2PEndpoint()
	if decodeEp == "" {
		t.Fatalf("expected non-empty P2PEndpoint on decode client")
	}

	kvBytes := bytes.Repeat([]byte("PD_DIRECT_PUSH_GO_KV_"), 512)
	if err := prefill.PushToPeer(decodeEp, "pd:go:layer-0", kvBytes); err != nil {
		t.Fatalf("PushToPeer failed: %v", err)
	}

	got, tier, err := decode.Get("pd:go:layer-0", 65536)
	if err != nil {
		t.Fatalf("decode Get after PushToPeer failed: %v", err)
	}
	if tier != TierL1Memory {
		t.Fatalf("expected immediate L1 hit (%d) on decode peer, got %d", TierL1Memory, tier)
	}
	if !bytes.Equal(got, kvBytes) {
		t.Fatalf("pushed KV payload mismatch")
	}
}

func TestGoConcurrentMultiGoroutineReadWriteAndStats(t *testing.T) {
	tmpDir := t.TempDir()
	nvmeDir := filepath.Join(tmpDir, "nvme_concurrent")
	cli, err := Open("memory=32MiB;disks=" + nvmeDir + ";disk_quota=16MiB;compression=lz")
	if err != nil {
		t.Fatalf("Open failed: %v", err)
	}
	defer cli.Close()

	const workers = 8
	const opsPerWorker = 40
	var wg sync.WaitGroup
	errCh := make(chan error, workers*opsPerWorker)

	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(wid int) {
			defer wg.Done()
			for i := 0; i < opsPerWorker; i++ {
				k := "go:conc:" + strconv.Itoa(wid) + ":" + strconv.Itoa(i)
				val := bytes.Repeat([]byte("G"+strconv.Itoa((wid+i)%10)), 1024)
				if err := cli.Put(k, val); err != nil {
					errCh <- err
					return
				}
				got, _, err := cli.Get(k, 8192)
				if err != nil {
					errCh <- err
					return
				}
				if !bytes.Equal(got, val) {
					errCh <- errors.New("concurrent payload mismatch for " + k)
					return
				}
			}
		}(w)
	}
	wg.Wait()
	close(errCh)
	for e := range errCh {
		t.Fatalf("concurrent goroutine failure: %v", e)
	}
	if err := cli.Flush(5000); err != nil {
		t.Fatalf("Flush failed: %v", err)
	}
	st := cli.Stats()
	if st.L1Hits < uint64(workers*opsPerWorker) || st.CrcMismatches != 0 {
		t.Fatalf("unexpected concurrent stats: %+v", st)
	}
}
