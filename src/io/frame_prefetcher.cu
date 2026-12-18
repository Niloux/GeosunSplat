/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "io/frame_prefetcher.hpp"
#include "base/cuda_check.hpp"
#include "io/scene_bundle.h"

#include <zlib.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

namespace geosun::splat {

namespace {

constexpr uint32_t kPackMagic = 0x4B505347u;     // "GSPK"
constexpr uint32_t kPackVersion = 1u;
constexpr uint32_t kChunkMagic = 0x4B435347u;    // "GSCK"
constexpr uint32_t kTrailerMagic = 0x45505347u;  // "GSPE"

uint64_t fnv1a_64(const uint8_t* data, size_t size) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < size; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

template <typename T>
T read_le(const uint8_t* p) noexcept {
  T val{};
  std::memcpy(&val, p, sizeof(T));
  return val;
}

// Layered downsampling policy for 2-bit MaskBand (0=Ignore, 1=Sky, 2=Transition, 3=Solid):
//   - Any Ignore(0) in source footprint                      -> Ignore(0)
//   - Mixed Sky(1) + Solid(3) (hard roofline / eave edge)    -> Ignore(0) (blocks cross-band sky bleed)
//   - Mixed Sky(1) + Transition(2) (no Solid; 1-2px wires)   -> Transition(2) (preserves wires, no Skybox pollution)
//   - Pure Sky(1)                                            -> Sky(1)
//   - Any Transition(2) (pure or mixed with Solid(3))        -> Transition(2)
//   - Pure Solid(3)                                          -> Solid(3)
__global__ void downsample_mask_2bit_priority_kernel(const uint8_t* packed_2bit,
                                                     int src_w,
                                                     int src_h,
                                                     uint8_t* out_band,
                                                     int dst_w,
                                                     int dst_h) {
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= dst_w || oy >= dst_h) return;

  const int ix0 = max(0, static_cast<int>(floorf(static_cast<float>(ox) * src_w / dst_w)));
  const int iy0 = max(0, static_cast<int>(floorf(static_cast<float>(oy) * src_h / dst_h)));
  int ix1 = static_cast<int>(ceilf(static_cast<float>(ox + 1) * src_w / dst_w)) - 1;
  int iy1 = static_cast<int>(ceilf(static_cast<float>(oy + 1) * src_h / dst_h)) - 1;
  ix1 = min(src_w - 1, max(ix0, ix1));
  iy1 = min(src_h - 1, max(iy0, iy1));

  uint32_t seen = 0u;
  for (int iy = iy0; iy <= iy1; ++iy) {
    const size_t row_base = static_cast<size_t>(iy) * src_w;
    for (int ix = ix0; ix <= ix1; ++ix) {
      const size_t idx = row_base + static_cast<size_t>(ix);
      const uint8_t b = (packed_2bit[idx >> 2] >> ((idx & 3u) * 2u)) & 0x3u;
      if (b == 0u) {
        out_band[static_cast<size_t>(oy) * dst_w + ox] = 0u;
        return;
      }
      seen |= (1u << b);
    }
  }

  uint8_t out_val = 3u;  // Pure Solid(3)
  if ((seen & (1u << 1)) != 0u) {
    if ((seen & (1u << 3)) != 0u) {
      out_val = 0u;  // Sky + Solid (+ optional Transition) -> Ignore
    } else if ((seen & (1u << 2)) != 0u) {
      out_val = 2u;  // Sky + Transition (no Solid) -> Transition
    } else {
      out_val = 1u;  // Pure Sky
    }
  } else if ((seen & (1u << 2)) != 0u) {
    out_val = 2u;  // Transition (pure or with Solid)
  }

  out_band[static_cast<size_t>(oy) * dst_w + ox] = out_val;
}

void byte_unshuffle_u16(const uint8_t* src, size_t count, uint16_t* dst) noexcept {
  const uint8_t* lo = src;
  const uint8_t* hi = src + count;
  for (size_t i = 0; i < count; ++i) {
    dst[i] = static_cast<uint16_t>(lo[i]) | (static_cast<uint16_t>(hi[i]) << 8);
  }
}

struct DecodedPackCpu {
  int mask_w = 0;
  int mask_h = 0;
  int sup_w = 0;
  int sup_h = 0;
  bool has_mask = false;
  bool has_depth = false;
  bool has_normal = false;
  std::vector<uint8_t> mask_packed;
  std::vector<uint16_t> depth_u16;
  std::vector<uint16_t> normal_oct16;
};

bool decode_supervision_chunk(const MappedFile& pack_file,
                              uint64_t pack_offset,
                              uint32_t pack_bytes,
                              uint32_t expected_image_id,
                              DecodedPackCpu& out,
                              std::vector<uint8_t>& inflate_scratch,
                              std::string& out_error) {
  out.has_mask = false;
  out.has_depth = false;
  out.has_normal = false;
  if (pack_bytes == 0) return true;
  if (!pack_file.is_open()) {
    out_error = "Frame references supervision pack chunk but supervision.pack is not open";
    return false;
  }
  if (pack_bytes < 28 || pack_offset > pack_file.size() ||
      pack_bytes > pack_file.size() - pack_offset) {
    out_error = "Invalid supervision.pack chunk bounds";
    return false;
  }

  const uint8_t* hdr = pack_file.data() + pack_offset;
  const uint32_t magic = read_le<uint32_t>(hdr + 0);
  const uint32_t image_id = read_le<uint32_t>(hdr + 4);
  const uint16_t mask_w = read_le<uint16_t>(hdr + 8);
  const uint16_t mask_h = read_le<uint16_t>(hdr + 10);
  const uint16_t sup_w = read_le<uint16_t>(hdr + 12);
  const uint16_t sup_h = read_le<uint16_t>(hdr + 14);
  const uint8_t channels = hdr[16];
  const uint8_t codec = hdr[17];
  const uint32_t uncomp_bytes = read_le<uint32_t>(hdr + 20);
  const uint32_t comp_bytes = read_le<uint32_t>(hdr + 24);

  if (magic != kChunkMagic) {
    out_error = "Bad supervision.pack chunk magic";
    return false;
  }
  if (expected_image_id != 0 && image_id != expected_image_id) {
    out_error = "supervision.pack chunk image_id mismatch";
    return false;
  }
  if (28u + comp_bytes != pack_bytes) {
    out_error = "supervision.pack chunk byte length mismatch";
    return false;
  }

  const uint8_t* payload = hdr + 28;
  const uint8_t* uncomp_ptr = payload;
  if (codec == 1) {
    inflate_scratch.resize(uncomp_bytes);
    uLongf dst_len = static_cast<uLongf>(uncomp_bytes);
    const int zrc = uncompress(inflate_scratch.data(), &dst_len, payload,
                               static_cast<uLong>(comp_bytes));
    if (zrc != Z_OK || dst_len != uncomp_bytes) {
      out_error = "zlib uncompress failed on supervision.pack chunk (rc=" +
                  std::to_string(zrc) + ")";
      return false;
    }
    uncomp_ptr = inflate_scratch.data();
  } else if (codec == 0) {
    if (comp_bytes != uncomp_bytes) {
      out_error = "Raw supervision chunk compressed_bytes != uncompressed_bytes";
      return false;
    }
  } else {
    out_error = "Unsupported supervision.pack codec: " + std::to_string(codec);
    return false;
  }

  size_t off = 0;
  out.mask_w = mask_w;
  out.mask_h = mask_h;
  out.sup_w = sup_w;
  out.sup_h = sup_h;

  if ((channels & 0x01u) != 0) {
    const size_t mask_bytes = (static_cast<size_t>(mask_w) * mask_h + 3) / 4;
    if (off + mask_bytes > uncomp_bytes) {
      out_error = "Truncated mask channel in supervision.pack";
      return false;
    }
    out.mask_packed.resize(mask_bytes);
    std::memcpy(out.mask_packed.data(), uncomp_ptr + off, mask_bytes);
    off += mask_bytes;
    out.has_mask = true;
  }

  const size_t sup_pixels = static_cast<size_t>(sup_w) * sup_h;
  if ((channels & 0x02u) != 0) {
    const size_t depth_bytes = sup_pixels * 2;
    if (off + depth_bytes > uncomp_bytes) {
      out_error = "Truncated depth channel in supervision.pack";
      return false;
    }
    out.depth_u16.resize(sup_pixels);
    if (codec == 1) {
      byte_unshuffle_u16(uncomp_ptr + off, sup_pixels, out.depth_u16.data());
    } else {
      std::memcpy(out.depth_u16.data(), uncomp_ptr + off, depth_bytes);
    }
    off += depth_bytes;
    out.has_depth = true;
  }

  if ((channels & 0x04u) != 0) {
    const size_t normal_bytes = sup_pixels * 2;
    if (off + normal_bytes > uncomp_bytes) {
      out_error = "Truncated normal channel in supervision.pack";
      return false;
    }
    out.normal_oct16.resize(sup_pixels);
    if (codec == 1) {
      byte_unshuffle_u16(uncomp_ptr + off, sup_pixels, out.normal_oct16.data());
    } else {
      std::memcpy(out.normal_oct16.data(), uncomp_ptr + off, normal_bytes);
    }
    off += normal_bytes;
    out.has_normal = true;
  }

  return true;
}

}  // namespace

// --- MappedFile ---

MappedFile::MappedFile(MappedFile&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)),
      file_handle_(std::exchange(other.file_handle_, nullptr)),
      map_handle_(std::exchange(other.map_handle_, nullptr)) {}

MappedFile& MappedFile::operator=(MappedFile&& other) noexcept {
  if (this != &other) {
    close();
    data_ = std::exchange(other.data_, nullptr);
    size_ = std::exchange(other.size_, 0);
    file_handle_ = std::exchange(other.file_handle_, nullptr);
    map_handle_ = std::exchange(other.map_handle_, nullptr);
  }
  return *this;
}

bool MappedFile::open(const std::filesystem::path& path, std::string& out_error) {
  close();
#ifdef _WIN32
  HANDLE hf = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
                          nullptr);
  if (hf == INVALID_HANDLE_VALUE) {
    out_error = "CreateFileW failed for MappedFile: err=" + std::to_string(GetLastError());
    return false;
  }
  LARGE_INTEGER fsize{};
  if (!GetFileSizeEx(hf, &fsize) || fsize.QuadPart <= 0) {
    CloseHandle(hf);
    out_error = "Empty or unreadable MappedFile";
    return false;
  }
  HANDLE hm = CreateFileMappingW(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (hm == nullptr) {
    const DWORD err = GetLastError();
    CloseHandle(hf);
    out_error = "CreateFileMappingW failed: err=" + std::to_string(err);
    return false;
  }
  const void* view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
  if (view == nullptr) {
    const DWORD err = GetLastError();
    CloseHandle(hm);
    CloseHandle(hf);
    out_error = "MapViewOfFile failed: err=" + std::to_string(err);
    return false;
  }
  file_handle_ = hf;
  map_handle_ = hm;
  data_ = static_cast<const uint8_t*>(view);
  size_ = static_cast<size_t>(fsize.QuadPart);
  return true;
#else
  out_error = "MappedFile implemented for Win32";
  return false;
#endif
}

void MappedFile::close() noexcept {
#ifdef _WIN32
  if (data_ != nullptr) {
    UnmapViewOfFile(data_);
    data_ = nullptr;
  }
  if (map_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(map_handle_));
    map_handle_ = nullptr;
  }
  if (file_handle_ != nullptr) {
    CloseHandle(static_cast<HANDLE>(file_handle_));
    file_handle_ = nullptr;
  }
#endif
  size_ = 0;
}

void launch_downsample_mask_2bit_priority(const uint8_t* d_packed_2bit,
                                         int src_w,
                                         int src_h,
                                         uint8_t* d_out_mask_band,
                                         int dst_w,
                                         int dst_h,
                                         cudaStream_t stream) {
  if (d_packed_2bit == nullptr || d_out_mask_band == nullptr ||
      src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
    return;
  }
  const dim3 block(16, 16);
  const dim3 grid((dst_w + 15) / 16, (dst_h + 15) / 16);
  downsample_mask_2bit_priority_kernel<<<grid, block, 0, stream>>>(
      d_packed_2bit, src_w, src_h, d_out_mask_band, dst_w, dst_h);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

// --- FramePrefetcher::Impl ---

struct FramePrefetcher::Impl {
  struct RingSlot {
    NvJpegDecoder::DecodeContext decode_ctx;
    PinnedBuffer<uint8_t> h_mask_packed;
    PinnedBuffer<uint16_t> h_depth_u16;
    PinnedBuffer<uint16_t> h_normal_oct16;

    GpuBuffer<uint8_t> d_mask_packed;
    GpuBuffer<uint8_t> d_mask_band;
    GpuBuffer<uint16_t> d_depth_u16;
    GpuBuffer<uint16_t> d_normal_oct16;
    DecodedImageGpu d_image;

    cudaStream_t stream = nullptr;
    cudaEvent_t ready_event = nullptr;
    cudaEvent_t consumed_event = nullptr;
    bool has_pending_consumer = false;
    bool has_pending_upload = false;

    FrameBatchGpu batch_meta{};
    bool ok = false;
    std::string error;

    size_t gpu_bytes() const noexcept {
      return d_mask_packed.capacity_bytes() + d_mask_band.capacity_bytes() +
             d_depth_u16.capacity_bytes() + d_normal_oct16.capacity_bytes() +
             d_image.rgb_chw.capacity_bytes() + decode_ctx.scratch_u8.capacity_bytes();
    }

    void init_cuda(NvJpegDecoder& dec) {
      if (stream == nullptr) {
        GSPLAT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      }
      if (ready_event == nullptr) {
        GSPLAT_CUDA_CHECK(cudaEventCreateWithFlags(&ready_event, cudaEventDisableTiming));
      }
      if (consumed_event == nullptr) {
        GSPLAT_CUDA_CHECK(cudaEventCreateWithFlags(&consumed_event, cudaEventDisableTiming));
      }
      dec.init_context(decode_ctx);
      has_pending_consumer = false;
      has_pending_upload = false;
      ok = false;
      error.clear();
    }

    void destroy_cuda(NvJpegDecoder& dec) noexcept {
      if (stream != nullptr) {
        cudaStreamSynchronize(stream);
      }
      if (has_pending_consumer && consumed_event != nullptr) {
        cudaEventSynchronize(consumed_event);
      }
      has_pending_consumer = false;
      has_pending_upload = false;
      dec.destroy_context(decode_ctx);
      if (consumed_event != nullptr) {
        cudaEventDestroy(consumed_event);
        consumed_event = nullptr;
      }
      if (ready_event != nullptr) {
        cudaEventDestroy(ready_event);
        ready_event = nullptr;
      }
      if (stream != nullptr) {
        cudaStreamDestroy(stream);
        stream = nullptr;
      }
    }
  };

  struct PreparedCpuItem {
    uint32_t frame_idx = 0;
    std::shared_ptr<const std::vector<uint8_t>> jpeg_bytes;
    std::shared_ptr<const DecodedPackCpu> pack;
    bool ok = false;
    std::string error;
  };

  std::vector<CameraFrameMeta> frames;
  PrefetcherOptions options;
  int device_id = 0;
  MappedFile pack_file;
  NvJpegDecoder prefetch_decoder;
  NvJpegDecoder eval_decoder;

  std::vector<RingSlot> ring;
  RingSlot eval_slot;
  cudaStream_t eval_consumer_stream = nullptr;
  bool eval_slot_in_use = false;
  std::atomic<size_t> ring_gpu_bytes{0};
  std::atomic<size_t> eval_slot_gpu_bytes{0};

  // Bounded RAM JPEG & decoded supervision pack cache.
  std::mutex cache_mutex;
  std::unordered_map<uint32_t, std::shared_ptr<const std::vector<uint8_t>>> jpeg_cache;
  std::unordered_map<uint32_t, std::shared_ptr<const DecodedPackCpu>> pack_cache;
  std::atomic<size_t> cached_bytes{0};

  // Worker pool for background disk + zlib + byte-unshuffle preparation,
  // plus dedicated background GPU uploader thread for decode + H2D onto ring slots.
  std::mutex queue_mutex;
  std::condition_variable queue_cv;
  std::condition_variable upload_cv;
  std::condition_variable ready_cv;
  std::deque<std::pair<uint64_t, uint32_t>> pending_indices;
  std::unordered_map<uint64_t, PreparedCpuItem> prepared_items;
  std::deque<size_t> free_slots;
  std::deque<size_t> ready_slots;
  int in_use_slot = -1;
  cudaStream_t last_consumer_stream = nullptr;
  uint64_t next_enqueue_ticket = 0;
  uint64_t next_upload_ticket = 0;
  uint64_t next_consume_ticket = 0;
  std::vector<std::thread> workers;
  std::thread gpu_uploader;
  bool stopping = false;

  ~Impl() { shutdown(); }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(queue_mutex);
      stopping = true;
    }
    queue_cv.notify_all();
    upload_cv.notify_all();
    ready_cv.notify_all();
    if (gpu_uploader.joinable()) {
      gpu_uploader.join();
    }
    for (auto& t : workers) {
      if (t.joinable()) t.join();
    }
    workers.clear();
    pending_indices.clear();
    prepared_items.clear();
    free_slots.clear();
    ready_slots.clear();
    if (in_use_slot >= 0 && static_cast<size_t>(in_use_slot) < ring.size() &&
        ring[static_cast<size_t>(in_use_slot)].consumed_event != nullptr) {
      auto& slot = ring[static_cast<size_t>(in_use_slot)];
      cudaEventRecord(slot.consumed_event, last_consumer_stream);
      slot.has_pending_consumer = true;
    }
    in_use_slot = -1;
    last_consumer_stream = nullptr;
    next_enqueue_ticket = 0;
    next_upload_ticket = 0;
    next_consume_ticket = 0;

    if (eval_slot_in_use && eval_slot.consumed_event != nullptr) {
      cudaEventRecord(eval_slot.consumed_event, eval_consumer_stream);
      eval_slot.has_pending_consumer = true;
      eval_slot_in_use = false;
    }
    eval_consumer_stream = nullptr;
    eval_slot.destroy_cuda(eval_decoder);
    eval_slot.d_mask_packed.free();
    eval_slot.d_mask_band.free();
    eval_slot.d_depth_u16.free();
    eval_slot.d_normal_oct16.free();
    eval_slot.d_image.rgb_chw.free();
    eval_slot.decode_ctx.scratch_u8.free();
    eval_slot_gpu_bytes.store(0, std::memory_order_relaxed);

    for (auto& slot : ring) {
      slot.destroy_cuda(prefetch_decoder);
    }
    ring.clear();
    ring_gpu_bytes.store(0, std::memory_order_relaxed);
    pack_file.close();
    {
      std::lock_guard<std::mutex> lk(cache_mutex);
      jpeg_cache.clear();
      pack_cache.clear();
      cached_bytes.store(0);
    }
  }

  bool load_jpeg_cached(uint32_t frame_idx,
                        std::shared_ptr<const std::vector<uint8_t>>& out_bytes,
                        std::string& out_error) {
    {
      std::lock_guard<std::mutex> lk(cache_mutex);
      auto it = jpeg_cache.find(frame_idx);
      if (it != jpeg_cache.end()) {
        out_bytes = it->second;
        return true;
      }
    }

    std::vector<uint8_t> raw_bytes;
    if (!read_file_bytes_utf8(frames[frame_idx].image_path, raw_bytes, out_error)) {
      return false;
    }
    const size_t byte_len = raw_bytes.size();
    auto shared_bytes = std::make_shared<std::vector<uint8_t>>(std::move(raw_bytes));

    if (byte_len <= options.ram_cache_bytes) {
      std::lock_guard<std::mutex> lk(cache_mutex);
      if (!jpeg_cache.contains(frame_idx) &&
          cached_bytes.load() + byte_len <= options.ram_cache_bytes) {
        cached_bytes.fetch_add(byte_len);
        jpeg_cache.emplace(frame_idx, shared_bytes);
      }
    }
    out_bytes = std::move(shared_bytes);
    return true;
  }

  static size_t decoded_pack_bytes(const DecodedPackCpu& p) noexcept {
    return p.mask_packed.size() + p.depth_u16.size() * sizeof(uint16_t) +
           p.normal_oct16.size() * sizeof(uint16_t);
  }

  bool load_pack_cached(uint32_t frame_idx,
                        std::shared_ptr<const DecodedPackCpu>& out_pack,
                        std::vector<uint8_t>& inflate_scratch,
                        std::string& out_error) {
    {
      std::lock_guard<std::mutex> lk(cache_mutex);
      if (auto it = pack_cache.find(frame_idx); it != pack_cache.end()) {
        out_pack = it->second;
        return true;
      }
    }

    const auto& meta = frames[frame_idx];
    auto decoded = std::make_shared<DecodedPackCpu>();
    if (!decode_supervision_chunk(pack_file, meta.pack_offset, meta.pack_bytes,
                                  meta.image_id, *decoded, inflate_scratch, out_error)) {
      return false;
    }

    const size_t byte_len = decoded_pack_bytes(*decoded);
    if (byte_len <= options.ram_cache_bytes) {
      std::lock_guard<std::mutex> lk(cache_mutex);
      if (!pack_cache.contains(frame_idx) &&
          cached_bytes.load() + byte_len <= options.ram_cache_bytes) {
        cached_bytes.fetch_add(byte_len);
        pack_cache.emplace(frame_idx, decoded);
      }
    }
    out_pack = std::move(decoded);
    return true;
  }

  void prepare_cpu_item(uint32_t frame_idx,
                        PreparedCpuItem& item,
                        std::vector<uint8_t>& inflate_scratch) {
    item.frame_idx = frame_idx;
    if (frame_idx >= frames.size()) {
      item.ok = false;
      item.error = "Frame index out of range";
      return;
    }
    if (!load_jpeg_cached(frame_idx, item.jpeg_bytes, item.error)) {
      item.ok = false;
      return;
    }
    if (!load_pack_cached(frame_idx, item.pack, inflate_scratch, item.error)) {
      item.ok = false;
      return;
    }
    item.ok = true;
  }

  void worker_loop() {
    std::vector<uint8_t> inflate_scratch;
    while (true) {
      std::pair<uint64_t, uint32_t> task{};
      {
        std::unique_lock<std::mutex> lk(queue_mutex);
        queue_cv.wait(lk, [&] {
          return stopping || (!pending_indices.empty() &&
                              prepared_items.size() < static_cast<size_t>(options.ring_slots * 2));
        });
        if (stopping) return;
        task = pending_indices.front();
        pending_indices.pop_front();
      }

      PreparedCpuItem item;
      prepare_cpu_item(task.second, item, inflate_scratch);

      {
        std::lock_guard<std::mutex> lk(queue_mutex);
        prepared_items.emplace(task.first, std::move(item));
      }
      upload_cv.notify_one();
    }
  }

  void enqueue_slot_upload(RingSlot& slot,
                           NvJpegDecoder& dec,
                           const PreparedCpuItem& item) {
    // Wait for prior consumer or producer work on this slot before overwriting buffers.
    if (slot.has_pending_consumer) {
      GSPLAT_CUDA_CHECK(cudaEventSynchronize(slot.consumed_event));
      slot.has_pending_consumer = false;
      slot.has_pending_upload = false;
    } else if (slot.has_pending_upload) {
      GSPLAT_CUDA_CHECK(cudaEventSynchronize(slot.ready_event));
      slot.has_pending_upload = false;
    }

    slot.batch_meta = FrameBatchGpu{};
    slot.error.clear();
    if (!item.ok) {
      slot.ok = false;
      slot.error = item.error;
      return;
    }

    if (!item.jpeg_bytes ||
        !dec.decode_memory_async(*item.jpeg_bytes, options.resize_factor, options.max_width,
                                 slot.decode_ctx, slot.d_image, slot.error, slot.stream)) {
      slot.ok = false;
      return;
    }

    const auto& meta = frames[item.frame_idx];
    const int dst_w = slot.d_image.width;
    const int dst_h = slot.d_image.height;

    const uint8_t* mask_ptr = nullptr;
    const uint16_t* depth_ptr = nullptr;
    const uint16_t* normal_ptr = nullptr;

    const DecodedPackCpu empty_pack{};
    const DecodedPackCpu& pack = (item.pack != nullptr) ? *item.pack : empty_pack;

    if (pack.has_mask && !pack.mask_packed.empty()) {
      slot.h_mask_packed.resize(pack.mask_packed.size());
      std::memcpy(slot.h_mask_packed.data(), pack.mask_packed.data(),
                  pack.mask_packed.size());
      slot.d_mask_packed.resize(slot.h_mask_packed.size(), slot.stream);
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          slot.d_mask_packed.data(), slot.h_mask_packed.data(),
          slot.h_mask_packed.size(), cudaMemcpyHostToDevice, slot.stream));

      slot.d_mask_band.resize(static_cast<size_t>(dst_w) * dst_h, slot.stream);
      launch_downsample_mask_2bit_priority(
          slot.d_mask_packed.data(), pack.mask_w, pack.mask_h,
          slot.d_mask_band.data(), dst_w, dst_h, slot.stream);
      mask_ptr = slot.d_mask_band.data();
    }

    if (pack.has_depth && !pack.depth_u16.empty()) {
      slot.h_depth_u16.resize(pack.depth_u16.size());
      std::memcpy(slot.h_depth_u16.data(), pack.depth_u16.data(),
                  pack.depth_u16.size() * sizeof(uint16_t));
      slot.d_depth_u16.resize(slot.h_depth_u16.size(), slot.stream);
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          slot.d_depth_u16.data(), slot.h_depth_u16.data(),
          slot.h_depth_u16.bytes(), cudaMemcpyHostToDevice, slot.stream));
      depth_ptr = slot.d_depth_u16.data();
    }

    if (pack.has_normal && !pack.normal_oct16.empty()) {
      slot.h_normal_oct16.resize(pack.normal_oct16.size());
      std::memcpy(slot.h_normal_oct16.data(), pack.normal_oct16.data(),
                  pack.normal_oct16.size() * sizeof(uint16_t));
      slot.d_normal_oct16.resize(slot.h_normal_oct16.size(), slot.stream);
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          slot.d_normal_oct16.data(), slot.h_normal_oct16.data(),
          slot.h_normal_oct16.bytes(), cudaMemcpyHostToDevice, slot.stream));
      normal_ptr = slot.d_normal_oct16.data();
    }

    GSPLAT_CUDA_CHECK(cudaEventRecord(slot.ready_event, slot.stream));
    slot.has_pending_upload = true;

    slot.batch_meta.uid = meta.uid;
    slot.batch_meta.camera_id = meta.camera_id;
    slot.batch_meta.width = dst_w;
    slot.batch_meta.height = dst_h;
    slot.batch_meta.rgb_chw = slot.d_image.rgb_chw.data();
    slot.batch_meta.mask_band = mask_ptr;
    slot.batch_meta.sup_w = pack.sup_w;
    slot.batch_meta.sup_h = pack.sup_h;
    slot.batch_meta.depth_u16 = depth_ptr;
    slot.batch_meta.normal_oct16 = normal_ptr;
    slot.batch_meta.depth_min_m = meta.depth_min_m;
    slot.batch_meta.depth_max_m = meta.depth_max_m;
    slot.batch_meta.blur_weight = meta.blur_weight;
    slot.ok = true;
  }

  void gpu_uploader_loop() {
    GSPLAT_CUDA_CHECK(cudaSetDevice(device_id));
    while (true) {
      size_t slot_idx = 0;
      PreparedCpuItem item;
      {
        std::unique_lock<std::mutex> lk(queue_mutex);
        upload_cv.wait(lk, [&] {
          return stopping ||
                 (!free_slots.empty() && prepared_items.contains(next_upload_ticket));
        });
        if (stopping) return;
        slot_idx = free_slots.front();
        free_slots.pop_front();
        auto it = prepared_items.find(next_upload_ticket);
        item = std::move(it->second);
        prepared_items.erase(it);
        ++next_upload_ticket;
      }
      queue_cv.notify_all();

      enqueue_slot_upload(ring[slot_idx], prefetch_decoder, item);
      {
        size_t total_ring = 0;
        for (const auto& s : ring) {
          total_ring += s.gpu_bytes();
        }
        ring_gpu_bytes.store(total_ring, std::memory_order_relaxed);
      }

      {
        std::lock_guard<std::mutex> lk(queue_mutex);
        ready_slots.push_back(slot_idx);
      }
      ready_cv.notify_all();
    }
  }
};

FramePrefetcher::FramePrefetcher() : impl_(std::make_unique<Impl>()) {}
FramePrefetcher::~FramePrefetcher() { close(); }

bool FramePrefetcher::init(std::vector<CameraFrameMeta> frames,
                          const std::filesystem::path& supervision_pack_path,
                          const PrefetcherOptions& options,
                          std::string& out_error) {
  close();
  GSPLAT_CUDA_CHECK(cudaGetDevice(&impl_->device_id));
  impl_->frames = std::move(frames);
  impl_->options = options;
  impl_->options.ring_slots = std::max(2, options.ring_slots);
  impl_->options.num_workers = std::max(1, options.num_workers);
  impl_->stopping = false;
  impl_->in_use_slot = -1;
  impl_->last_consumer_stream = nullptr;
  impl_->eval_consumer_stream = nullptr;
  impl_->eval_slot_in_use = false;

  if (!supervision_pack_path.empty()) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(supervision_pack_path, ec)) {
      const auto u8 = supervision_pack_path.u8string();
      out_error = "Required supervision pack not found: " +
                  std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
      return false;
    }
    if (!impl_->pack_file.open(supervision_pack_path, out_error)) {
      return false;
    }
    const size_t psz = impl_->pack_file.size();
    if (psz < 32) {
      out_error = "supervision.pack too small";
      impl_->pack_file.close();
      return false;
    }
    const uint8_t* data = impl_->pack_file.data();
    const uint32_t magic = read_le<uint32_t>(data + 0);
    const uint32_t version = read_le<uint32_t>(data + 4);
    const uint32_t trailer_magic = read_le<uint32_t>(data + psz - 12);
    if (magic != kPackMagic || version != kPackVersion || trailer_magic != kTrailerMagic) {
      out_error = "Invalid supervision.pack header or trailer magic/version";
      impl_->pack_file.close();
      return false;
    }
    if (options.verify_pack_checksum) {
      const uint64_t stored_hash = read_le<uint64_t>(data + psz - 8);
      const uint64_t actual_hash = fnv1a_64(data, psz - 8);
      if (stored_hash != actual_hash) {
        out_error = "supervision.pack FNV-1a-64 checksum mismatch";
        impl_->pack_file.close();
        return false;
      }
    }
  }

  impl_->ring.resize(static_cast<size_t>(impl_->options.ring_slots));
  impl_->free_slots.clear();
  impl_->ready_slots.clear();
  for (size_t i = 0; i < impl_->ring.size(); ++i) {
    impl_->ring[i].init_cuda(impl_->prefetch_decoder);
    impl_->free_slots.push_back(i);
  }
  impl_->eval_slot.init_cuda(impl_->eval_decoder);

  impl_->gpu_uploader = std::thread([this]() { impl_->gpu_uploader_loop(); });
  for (int w = 0; w < impl_->options.num_workers; ++w) {
    impl_->workers.emplace_back([this]() { impl_->worker_loop(); });
  }
  return true;
}

void FramePrefetcher::close() {
  if (impl_) {
    impl_->shutdown();
  }
}

void FramePrefetcher::enqueue_schedule(std::span<const uint32_t> frame_indices) {
  {
    std::lock_guard<std::mutex> lk(impl_->queue_mutex);
    for (uint32_t idx : frame_indices) {
      impl_->pending_indices.emplace_back(impl_->next_enqueue_ticket++, idx);
    }
  }
  impl_->queue_cv.notify_all();
  impl_->ready_cv.notify_all();
}

bool FramePrefetcher::next_frame(FrameBatchGpu& out_batch,
                                 std::string& out_error,
                                 cudaStream_t consumer_stream) {
  {
    std::lock_guard<std::mutex> lk(impl_->queue_mutex);
    if (impl_->in_use_slot >= 0) {
      auto& prev_slot = impl_->ring[static_cast<size_t>(impl_->in_use_slot)];
      GSPLAT_CUDA_CHECK(cudaEventRecord(prev_slot.consumed_event, impl_->last_consumer_stream));
      prev_slot.has_pending_consumer = true;
      impl_->free_slots.push_back(static_cast<size_t>(impl_->in_use_slot));
      impl_->in_use_slot = -1;
    }
  }
  impl_->upload_cv.notify_one();

  size_t slot_idx = 0;
  {
    std::unique_lock<std::mutex> lk(impl_->queue_mutex);
    impl_->ready_cv.wait(lk, [&] {
      return impl_->stopping ||
             !impl_->ready_slots.empty() ||
             (impl_->next_consume_ticket >= impl_->next_enqueue_ticket);
    });
    if (impl_->ready_slots.empty()) {
      out_error = "No scheduled frames available in FramePrefetcher";
      return false;
    }
    slot_idx = impl_->ready_slots.front();
    impl_->ready_slots.pop_front();
    ++impl_->next_consume_ticket;
    impl_->in_use_slot = static_cast<int>(slot_idx);
    impl_->last_consumer_stream = consumer_stream;
  }

  auto& slot = impl_->ring[slot_idx];
  if (!slot.ok) {
    out_error = slot.error;
    return false;
  }

  if (consumer_stream != nullptr) {
    GSPLAT_CUDA_CHECK(cudaStreamWaitEvent(consumer_stream, slot.ready_event, 0));
  } else {
    GSPLAT_CUDA_CHECK(cudaEventSynchronize(slot.ready_event));
  }

  out_batch = slot.batch_meta;
  return true;
}

bool FramePrefetcher::fetch_frame(uint32_t frame_index,
                                  FrameBatchGpu& out_batch,
                                  std::string& out_error,
                                  cudaStream_t consumer_stream) {
  if (impl_->eval_slot_in_use) {
    GSPLAT_CUDA_CHECK(cudaEventRecord(impl_->eval_slot.consumed_event, impl_->eval_consumer_stream));
    impl_->eval_slot.has_pending_consumer = true;
    impl_->eval_slot_in_use = false;
  }

  Impl::PreparedCpuItem item;
  std::vector<uint8_t> scratch;
  impl_->prepare_cpu_item(frame_index, item, scratch);
  impl_->enqueue_slot_upload(impl_->eval_slot, impl_->eval_decoder, item);
  impl_->eval_slot_gpu_bytes.store(impl_->eval_slot.gpu_bytes(), std::memory_order_relaxed);
  if (!impl_->eval_slot.ok) {
    out_error = impl_->eval_slot.error;
    return false;
  }

  if (consumer_stream != nullptr) {
    GSPLAT_CUDA_CHECK(cudaStreamWaitEvent(consumer_stream, impl_->eval_slot.ready_event, 0));
  } else {
    GSPLAT_CUDA_CHECK(cudaEventSynchronize(impl_->eval_slot.ready_event));
  }
  impl_->eval_consumer_stream = consumer_stream;
  impl_->eval_slot_in_use = true;
  out_batch = impl_->eval_slot.batch_meta;
  return true;
}

size_t FramePrefetcher::frame_count() const noexcept { return impl_->frames.size(); }

size_t FramePrefetcher::cached_jpeg_bytes() const noexcept {
  return impl_->cached_bytes.load();
}

size_t FramePrefetcher::gpu_memory_bytes() const noexcept {
  return impl_->ring_gpu_bytes.load(std::memory_order_relaxed) +
         impl_->eval_slot_gpu_bytes.load(std::memory_order_relaxed);
}

}  // namespace geosun::splat
