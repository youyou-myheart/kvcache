// Package kvcache provides a turnkey Go CGO SDK over libkvcache_c,
// enabling Go microservices (such as fos / vecdb / inference gateways)
// to manage local DRAM, multi-disk NVMe, FStore/S3 L3, and P2P clustering.
package kvcache

/*
#cgo CFLAGS: -I${SRCDIR}/../../include
#cgo LDFLAGS: -L${SRCDIR}/../../build -lkvcache_c
#include <stdlib.h>
#include "kvcache/kvcache_c.h"
*/
import "C"
import (
	"errors"
	"fmt"
	"unsafe"
)

var ErrNotFound = errors.New("kvcache: key not found")

type Tier int

const (
	TierNone      Tier = 0
	TierL1Memory  Tier = 1
	TierL2Nvme    Tier = 2
	TierL3Backend Tier = 3
	TierPeerL1    Tier = 4
	TierShmL1     Tier = 5
)

type Stats struct {
	L1Hits               uint64
	ShmHits              uint64
	PeerP2PHits          uint64
	L2Hits               uint64
	L3Hits               uint64
	Misses               uint64
	L1UsedBytes          uint64
	L2UsedBytes          uint64
	WriteDropped         uint64
	CrcMismatches        uint64
	CompressedBytesSaved uint64
}

type Client struct {
	eng *C.kvcache_engine_t
}

// Open initializes a multi-tier kvcache Client from a DSL string
// (e.g. "memory=auto:25%;disks=/nvme0/kv;remote=s3://127.0.0.1:9100/kv")
// or from KVCACHE_* environment variables when dsl is empty.
func Open(dsl string) (*Client, error) {
	var cDsl *C.char
	if dsl != "" {
		cDsl = C.CString(dsl)
		defer C.free(unsafe.Pointer(cDsl))
	}
	var eng *C.kvcache_engine_t
	rc := C.kvcache_c_open(cDsl, &eng)
	if rc != 0 {
		return nil, fmt.Errorf("kvcache_c_open failed with status code %d", int(rc))
	}
	return &Client{eng: eng}, nil
}

func (c *Client) Close() {
	if c != nil && c.eng != nil {
		C.kvcache_c_destroy(c.eng)
		c.eng = nil
	}
}

func (c *Client) Put(key string, payload []byte) error {
	if len(payload) == 0 {
		return errors.New("kvcache: empty payload")
	}
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))

	rc := C.kvcache_c_put_str(c.eng, cKey, unsafe.Pointer(&payload[0]), C.size_t(len(payload)))
	if rc != 0 {
		return fmt.Errorf("kvcache_c_put_str failed with status %d", int(rc))
	}
	return nil
}

func (c *Client) Get(key string, maxBytes int) ([]byte, Tier, error) {
	if maxBytes <= 0 {
		maxBytes = 4 * 1024 * 1024
	}
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))

	buf := make([]byte, maxBytes)
	cLen := C.size_t(maxBytes)
	var cTier C.int
	rc := C.kvcache_c_get_str(c.eng, cKey, unsafe.Pointer(&buf[0]), &cLen, &cTier)
	if rc == 1 {
		return nil, TierNone, ErrNotFound
	}
	originTier := Tier(cTier)
	if rc == 3 && int(cLen) > maxBytes {
		// Retry once with exact required size; preserve true originTier before L1 promotion.
		buf = make([]byte, int(cLen))
		var retryTier C.int
		rc = C.kvcache_c_get_str(c.eng, cKey, unsafe.Pointer(&buf[0]), &cLen, &retryTier)
		if originTier == TierNone {
			originTier = Tier(retryTier)
		}
	}
	if rc != 0 {
		return nil, TierNone, fmt.Errorf("kvcache_c_get_str failed with status %d", int(rc))
	}
	return buf[:int(cLen)], originTier, nil
}

func (c *Client) Flush(timeoutMs uint32) error {
	rc := C.kvcache_c_flush(c.eng, C.uint32_t(timeoutMs))
	if rc != 0 {
		return fmt.Errorf("kvcache_c_flush failed with status %d", int(rc))
	}
	return nil
}

func (c *Client) ExportPrometheus() string {
	buf := make([]byte, 16384)
	n := C.kvcache_c_export_prometheus(c.eng, (*C.char)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)))
	return string(buf[:int(n)])
}

func (c *Client) P2PEndpoint() string {
	buf := make([]byte, 256)
	n := C.kvcache_c_p2p_endpoint(c.eng, (*C.char)(unsafe.Pointer(&buf[0])), C.size_t(len(buf)))
	return string(buf[:int(n)])
}

func (c *Client) PushToPeer(peerEndpoint string, key string, payload []byte) error {
	if len(payload) == 0 {
		return errors.New("kvcache: empty payload")
	}
	cPeer := C.CString(peerEndpoint)
	defer C.free(unsafe.Pointer(cPeer))
	cKey := C.CString(key)
	defer C.free(unsafe.Pointer(cKey))

	rc := C.kvcache_c_push_str_to_peer(c.eng, cPeer, cKey, unsafe.Pointer(&payload[0]), C.size_t(len(payload)))
	if rc != 0 {
		return fmt.Errorf("kvcache_c_push_str_to_peer failed with status %d", int(rc))
	}
	return nil
}

func (c *Client) Stats() Stats {
	var st C.kvcache_c_stats_t
	C.kvcache_c_get_stats(c.eng, &st)
	return Stats{
		L1Hits:               uint64(st.l1_hits),
		ShmHits:              uint64(st.shm_hits),
		PeerP2PHits:          uint64(st.peer_p2p_hits),
		L2Hits:               uint64(st.l2_hits),
		L3Hits:               uint64(st.l3_hits),
		Misses:               uint64(st.misses),
		L1UsedBytes:          uint64(st.l1_used_bytes),
		L2UsedBytes:          uint64(st.l2_used_bytes),
		WriteDropped:         uint64(st.write_dropped),
		CrcMismatches:        uint64(st.crc_mismatches),
		CompressedBytesSaved: uint64(st.compressed_bytes_saved),
	}
}
