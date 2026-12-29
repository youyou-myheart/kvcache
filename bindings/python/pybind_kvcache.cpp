// Optional pybind11 zero-copy extension module for PyTorch / vLLM / SGLang.
// Enable via CMake: -DKVCACHE_BUILD_PYBIND=ON

#include "kvcache/codec.hpp"
#include "kvcache/kvcache.hpp"
#include "kvcache/transfer.hpp"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

PYBIND11_MODULE(_kvcache_ext, m) {
    m.doc() = "Zero-copy C++20 pybind11 binding for libkvcache";

    py::class_<kvcache::BufferHandle>(m, "BufferHandle", py::buffer_protocol())
        .def_property_readonly("size", &kvcache::BufferHandle::size)
        .def_property_readonly("data_ptr", [](kvcache::BufferHandle& h) {
            return reinterpret_cast<std::uintptr_t>(h.data());
        })
        .def_buffer([](kvcache::BufferHandle& h) -> py::buffer_info {
            return py::buffer_info(
                h.data(),
                sizeof(std::uint8_t),
                py::format_descriptor<std::uint8_t>::format(),
                1,
                {h.size()},
                {sizeof(std::uint8_t)});
        });

    py::class_<kvcache::KVCacheEngine>(m, "KVCacheEngine")
        .def("allocate_buffer", [](kvcache::KVCacheEngine& eng, std::size_t bytes) {
            auto r = eng.AllocateBuffer(bytes);
            if (!r.ok()) throw std::runtime_error(r.status().message());
            return std::move(r).value();
        })
        .def("put_raw_ptr", [](kvcache::KVCacheEngine& eng,
                               const std::string& key_hex,
                               std::uintptr_t src_ptr,
                               std::size_t nbytes) {
            auto key = kvcache::BlockKey::FromHex(key_hex);
            if (!key) throw std::invalid_argument("invalid 64-char hex BlockKey");
            auto buf_or = eng.AllocateBuffer(nbytes);
            if (!buf_or.ok()) throw std::runtime_error(buf_or.status().message());
            auto buf = std::move(buf_or).value();
            std::memcpy(buf.data(), reinterpret_cast<const void*>(src_ptr), nbytes);
            auto s = eng.Put(*key, std::move(buf));
            if (!s.ok()) throw std::runtime_error(s.message());
        })
        .def("get_to_raw_ptr", [](kvcache::KVCacheEngine& eng,
                                  const std::string& key_hex,
                                  std::uintptr_t dst_ptr,
                                  std::size_t cap_bytes) -> std::pair<bool, int> {
            auto key = kvcache::BlockKey::FromHex(key_hex);
            if (!key) throw std::invalid_argument("invalid 64-char hex BlockKey");
            auto r = eng.Get(*key);
            if (!r.status.ok()) return {false, 0};
            if (cap_bytes < r.buffer.size()) {
                throw std::runtime_error("destination tensor buffer too small");
            }
            std::memcpy(reinterpret_cast<void*>(dst_ptr), r.buffer.data(), r.buffer.size());
            return {true, static_cast<int>(r.source_tier)};
        })
        .def("p2p_endpoint", &kvcache::KVCacheEngine::P2PEndpoint)
        .def("save_paged_tensors", [](kvcache::KVCacheEngine& eng,
                                      const std::vector<std::string>& key_hexes,
                                      std::uintptr_t k_base_ptr,
                                      std::uintptr_t v_base_ptr,
                                      const std::vector<std::int32_t>& block_ids,
                                      std::size_t page_stride_bytes,
                                      std::size_t page_copy_bytes) {
            std::vector<kvcache::BlockKey> keys;
            keys.reserve(key_hexes.size());
            for (const auto& h : key_hexes) {
                auto k = kvcache::BlockKey::FromHex(h);
                if (!k) throw std::invalid_argument("invalid 64-char hex BlockKey");
                keys.push_back(*k);
            }
            kvcache::PagedTransferEngine xfer(/*use_cuda_stream=*/true);
            auto st = xfer.SavePagedBlocks(
                eng, keys,
                reinterpret_cast<const void*>(k_base_ptr),
                v_base_ptr ? reinterpret_cast<const void*>(v_base_ptr) : nullptr,
                block_ids, page_stride_bytes, page_copy_bytes);
            if (!st.ok()) throw std::runtime_error(st.message());
        })
        .def("load_paged_tensors", [](kvcache::KVCacheEngine& eng,
                                      const std::vector<std::string>& key_hexes,
                                      std::uintptr_t k_base_ptr,
                                      std::uintptr_t v_base_ptr,
                                      const std::vector<std::int32_t>& block_ids,
                                      std::size_t page_stride_bytes,
                                      std::size_t page_copy_bytes) -> std::size_t {
            std::vector<kvcache::BlockKey> keys;
            keys.reserve(key_hexes.size());
            for (const auto& h : key_hexes) {
                auto k = kvcache::BlockKey::FromHex(h);
                if (!k) throw std::invalid_argument("invalid 64-char hex BlockKey");
                keys.push_back(*k);
            }
            kvcache::PagedTransferEngine xfer(/*use_cuda_stream=*/true);
            auto res = xfer.LoadPagedBlocks(
                eng, keys,
                reinterpret_cast<void*>(k_base_ptr),
                v_base_ptr ? reinterpret_cast<void*>(v_base_ptr) : nullptr,
                block_ids, page_stride_bytes, page_copy_bytes);
            if (!res.ok()) throw std::runtime_error(res.status().message());
            return res.value();
        })
        .def("export_prometheus", &kvcache::KVCacheEngine::ExportPrometheus);
}
