// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/CudaImageOps.hpp>

#include <cuda_runtime.h>
#include <cmath>

namespace okvis {
namespace depth {
namespace {

__global__ void resizeBgrToRgbNchwKernel(const unsigned char* src,
                                         int src_w, int src_h,
                                         float* dst,
                                         int dst_w, int dst_h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dst_w || y >= dst_h) return;

  const float sx = (x + 0.5f) * (static_cast<float>(src_w) / dst_w) - 0.5f;
  const float sy = (y + 0.5f) * (static_cast<float>(src_h) / dst_h) - 0.5f;
  const int x0 = max(0, min(src_w - 1, static_cast<int>(floorf(sx))));
  const int y0 = max(0, min(src_h - 1, static_cast<int>(floorf(sy))));
  const int x1 = min(src_w - 1, x0 + 1);
  const int y1 = min(src_h - 1, y0 + 1);
  const float wx = fminf(1.0f, fmaxf(0.0f, sx - x0));
  const float wy = fminf(1.0f, fmaxf(0.0f, sy - y0));

  const std::size_t plane = static_cast<std::size_t>(dst_w) * dst_h;
  const std::size_t out_idx = static_cast<std::size_t>(y) * dst_w + x;

  for (int c = 0; c < 3; ++c) {
    const int bgr_c = 2 - c;  // BGR -> RGB
    const float v00 = src[(static_cast<std::size_t>(y0) * src_w + x0) * 3 + bgr_c];
    const float v10 = src[(static_cast<std::size_t>(y0) * src_w + x1) * 3 + bgr_c];
    const float v01 = src[(static_cast<std::size_t>(y1) * src_w + x0) * 3 + bgr_c];
    const float v11 = src[(static_cast<std::size_t>(y1) * src_w + x1) * 3 + bgr_c];
    const float val = ((v00 * (1.0f - wx) + v10 * wx) * (1.0f - wy) +
                       (v01 * (1.0f - wx) + v11 * wx) * wy) * (1.0f / 255.0f);
    dst[static_cast<std::size_t>(c) * plane + out_idx] = val;
  }
}

__global__ void upsampleDepthKernel(const float* src_depth,
                                    const unsigned char* src_mask,
                                    int src_w, int src_h,
                                    float* dst_depth,
                                    unsigned char* dst_mask,
                                    int dst_w, int dst_h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dst_w || y >= dst_h) return;

  const float sx = (x + 0.5f) * (static_cast<float>(src_w) / dst_w) - 0.5f;
  const float sy = (y + 0.5f) * (static_cast<float>(src_h) / dst_h) - 0.5f;
  const int x0 = max(0, min(src_w - 1, static_cast<int>(floorf(sx))));
  const int y0 = max(0, min(src_h - 1, static_cast<int>(floorf(sy))));
  const int x1 = min(src_w - 1, x0 + 1);
  const int y1 = min(src_h - 1, y0 + 1);
  const float wx = fminf(1.0f, fmaxf(0.0f, sx - x0));
  const float wy = fminf(1.0f, fmaxf(0.0f, sy - y0));

  const int idx00 = y0 * src_w + x0;
  const int idx10 = y0 * src_w + x1;
  const int idx01 = y1 * src_w + x0;
  const int idx11 = y1 * src_w + x1;

  const float w00 = (!src_mask || src_mask[idx00]) ? (1.0f - wx) * (1.0f - wy) : 0.0f;
  const float w10 = (!src_mask || src_mask[idx10]) ? wx * (1.0f - wy) : 0.0f;
  const float w01 = (!src_mask || src_mask[idx01]) ? (1.0f - wx) * wy : 0.0f;
  const float w11 = (!src_mask || src_mask[idx11]) ? wx * wy : 0.0f;
  const float w_sum = w00 + w10 + w01 + w11;

  const std::size_t out_idx = static_cast<std::size_t>(y) * dst_w + x;
  if (w_sum > 1e-6f) {
    const float d = (w00 * src_depth[idx00] + w10 * src_depth[idx10] +
                     w01 * src_depth[idx01] + w11 * src_depth[idx11]) / w_sum;
    dst_depth[out_idx] = d;
    if (dst_mask) dst_mask[out_idx] = (d > 0.0f) ? 255 : 0;
  } else {
    dst_depth[out_idx] = 0.0f;
    if (dst_mask) dst_mask[out_idx] = 0;
  }
}

__global__ void remapBgrKernel(const unsigned char* src,
                               int src_w, int src_h,
                               const float* map_x,
                               const float* map_y,
                               unsigned char* dst,
                               int dst_w, int dst_h) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= dst_w || y >= dst_h) return;

  const std::size_t idx = static_cast<std::size_t>(y) * dst_w + x;
  const float sx = map_x[idx];
  const float sy = map_y[idx];
  const std::size_t out_base = idx * 3;
  if (sx < 0.0f || sy < 0.0f || sx >= static_cast<float>(src_w - 1) ||
      sy >= static_cast<float>(src_h - 1)) {
    dst[out_base + 0] = 0;
    dst[out_base + 1] = 0;
    dst[out_base + 2] = 0;
    return;
  }

  const int x0 = static_cast<int>(floorf(sx));
  const int y0 = static_cast<int>(floorf(sy));
  const int x1 = min(src_w - 1, x0 + 1);
  const int y1 = min(src_h - 1, y0 + 1);
  const float wx = sx - x0;
  const float wy = sy - y0;

  const std::size_t b00 = (static_cast<std::size_t>(y0) * src_w + x0) * 3;
  const std::size_t b10 = (static_cast<std::size_t>(y0) * src_w + x1) * 3;
  const std::size_t b01 = (static_cast<std::size_t>(y1) * src_w + x0) * 3;
  const std::size_t b11 = (static_cast<std::size_t>(y1) * src_w + x1) * 3;

  for (int c = 0; c < 3; ++c) {
    const float v = (src[b00 + c] * (1.0f - wx) + src[b10 + c] * wx) * (1.0f - wy) +
                    (src[b01 + c] * (1.0f - wx) + src[b11 + c] * wx) * wy;
    dst[out_base + c] = static_cast<unsigned char>(fminf(255.0f, fmaxf(0.0f, v + 0.5f)));
  }
}

struct ProjParams {
  float r00, r01, r02, tx;
  float r10, r11, r12, ty;
  float r20, r21, r22, tz;
  float fx, fy, cx, cy;
  int w, h;
  float min_d, max_d;
};

__global__ void projectLidarPointsKernel(const float4* pts, std::size_t num_pts,
                                         ProjParams p,
                                         unsigned long long* zbuf) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= num_pts) return;

  const float4 pw = pts[i];
  const float zc = p.r20 * pw.x + p.r21 * pw.y + p.r22 * pw.z + p.tz;
  if (zc < p.min_d || zc > p.max_d) return;

  const float xc = p.r00 * pw.x + p.r01 * pw.y + p.r02 * pw.z + p.tx;
  const float yc = p.r10 * pw.x + p.r11 * pw.y + p.r12 * pw.z + p.ty;
  const int u = __float2int_rn(p.fx * (xc / zc) + p.cx);
  const int v = __float2int_rn(p.fy * (yc / zc) + p.cy);
  if (u < 0 || u >= p.w || v < 0 || v >= p.h) return;

  const unsigned int z_bits = __float_as_uint(zc);
  const unsigned long long packed = (static_cast<unsigned long long>(z_bits) << 32) | 1ULL;
  atomicMin(&zbuf[static_cast<std::size_t>(v) * p.w + u], packed);
}

__global__ void zbufToSparseDepthKernel(const unsigned long long* __restrict__ zbuf,
                                        int w, int h,
                                        float min_d, float max_d,
                                        float* __restrict__ sparse_depth,
                                        const unsigned char* __restrict__ bgr_in,
                                        unsigned char* __restrict__ proj_bgr_out) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h) return;

  const std::size_t idx = static_cast<std::size_t>(y) * w + x;
  const unsigned long long val = zbuf[idx];
  float d = 0.0f;
  if (val != 0xFFFFFFFFFFFFFFFFULL) {
    const float zc = __uint_as_float(static_cast<unsigned int>(val >> 32));
    // Local 5x5 occlusion check: reject background points peeking through foreground gaps.
    float z_min_nb = zc;
    const int x0 = max(0, x - 2), x1 = min(w - 1, x + 2);
    const int y0 = max(0, y - 2), y1 = min(h - 1, y + 2);
    for (int ny = y0; ny <= y1; ++ny) {
      const std::size_t row = static_cast<std::size_t>(ny) * w;
      for (int nx = x0; nx <= x1; ++nx) {
        const unsigned long long nb = zbuf[row + nx];
        if (nb != 0xFFFFFFFFFFFFFFFFULL) {
          const float zd = __uint_as_float(static_cast<unsigned int>(nb >> 32));
          if (zd < z_min_nb) z_min_nb = zd;
        }
      }
    }
    const float tol = fmaxf(0.5f, 0.12f * z_min_nb);
    if (zc <= z_min_nb + tol && zc >= min_d && zc <= max_d) {
      d = zc;
    }
  }
  sparse_depth[idx] = d;

  if (proj_bgr_out && bgr_in) {
    // Render 3x3 dilated dots in debug visualization only (d_sparse_depth stays exact 1x1).
    float vis_d = d;
    if (vis_d <= 0.0f) {
      const int vx0 = max(0, x - 1), vx1 = min(w - 1, x + 1);
      const int vy0 = max(0, y - 1), vy1 = min(h - 1, y + 1);
      float best_d = max_d + 1.0f;
      for (int ny = vy0; ny <= vy1; ++ny) {
        const std::size_t row = static_cast<std::size_t>(ny) * w;
        for (int nx = vx0; nx <= vx1; ++nx) {
          const unsigned long long nb = zbuf[row + nx];
          if (nb != 0xFFFFFFFFFFFFFFFFULL) {
            const float zd = __uint_as_float(static_cast<unsigned int>(nb >> 32));
            if (zd >= min_d && zd <= max_d && zd < best_d) best_d = zd;
          }
        }
      }
      if (best_d <= max_d) vis_d = best_d;
    }

    const std::size_t base = idx * 3;
    if (vis_d > 0.0f) {
      const float t = fminf(1.0f, fmaxf(0.0f, (vis_d - min_d) / fmaxf(1.0f, 35.0f - min_d)));
      const unsigned char r = static_cast<unsigned char>(255.0f * fmaxf(0.0f, 1.0f - 2.0f * t));
      const unsigned char g = static_cast<unsigned char>(255.0f * (1.0f - fabsf(2.0f * t - 1.0f)));
      const unsigned char b = static_cast<unsigned char>(255.0f * fmaxf(0.0f, 2.0f * t - 1.0f));
      proj_bgr_out[base + 0] = b;
      proj_bgr_out[base + 1] = g;
      proj_bgr_out[base + 2] = r;
    } else {
      proj_bgr_out[base + 0] = bgr_in[base + 0];
      proj_bgr_out[base + 1] = bgr_in[base + 1];
      proj_bgr_out[base + 2] = bgr_in[base + 2];
    }
  }
}

}  // namespace

bool resizeBgrToRgbNchwGpu(const unsigned char* d_src_bgr,
                           int src_w, int src_h,
                           float* d_dst_nchw,
                           int dst_w, int dst_h,
                           cudaStream_t stream) {
  if (!d_src_bgr || !d_dst_nchw || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
    return false;
  }
  const dim3 block(16, 16);
  const dim3 grid((dst_w + 15) / 16, (dst_h + 15) / 16);
  resizeBgrToRgbNchwKernel<<<grid, block, 0, stream>>>(
      d_src_bgr, src_w, src_h, d_dst_nchw, dst_w, dst_h);
  return cudaGetLastError() == cudaSuccess;
}

bool upsampleDepthBilinearGpu(const float* d_src_depth,
                              const unsigned char* d_src_mask,
                              int src_w, int src_h,
                              float* d_dst_depth,
                              unsigned char* d_dst_mask,
                              int dst_w, int dst_h,
                              cudaStream_t stream) {
  if (!d_src_depth || !d_dst_depth || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
    return false;
  }
  const dim3 block(16, 16);
  const dim3 grid((dst_w + 15) / 16, (dst_h + 15) / 16);
  upsampleDepthKernel<<<grid, block, 0, stream>>>(
      d_src_depth, d_src_mask, src_w, src_h, d_dst_depth, d_dst_mask, dst_w, dst_h);
  return cudaGetLastError() == cudaSuccess;
}

bool remapBgrGpu(const unsigned char* d_src_bgr,
                 int src_w, int src_h,
                 const float* d_map_x,
                 const float* d_map_y,
                 unsigned char* d_dst_bgr,
                 int dst_w, int dst_h,
                 cudaStream_t stream) {
  if (!d_src_bgr || !d_map_x || !d_map_y || !d_dst_bgr) return false;
  const dim3 block(16, 16);
  const dim3 grid((dst_w + 15) / 16, (dst_h + 15) / 16);
  remapBgrKernel<<<grid, block, 0, stream>>>(
      d_src_bgr, src_w, src_h, d_map_x, d_map_y, d_dst_bgr, dst_w, dst_h);
  return cudaGetLastError() == cudaSuccess;
}

bool projectLidarMapToImageGpu(const float4* d_points_W,
                               std::size_t num_points,
                               const Eigen::Isometry3d& T_WC,
                               const Eigen::Matrix3d& K_rect,
                               int img_w, int img_h,
                               float min_depth_m, float max_depth_m,
                               unsigned long long* d_zbuf,
                               float* d_sparse_depth,
                               const unsigned char* d_bgr_in,
                               unsigned char* d_proj_bgr_out,
                               cudaStream_t stream) {
  if (!d_zbuf || !d_sparse_depth || img_w <= 0 || img_h <= 0) return false;
  const std::size_t num_pixels = static_cast<std::size_t>(img_w) * img_h;
  if (cudaMemsetAsync(d_zbuf, 0xFF, num_pixels * sizeof(unsigned long long), stream) != cudaSuccess) {
    return false;
  }

  if (d_points_W && num_points > 0) {
    const Eigen::Isometry3d T_CW = T_WC.inverse();
    const Eigen::Matrix3d R = T_CW.linear();
    const Eigen::Vector3d t = T_CW.translation();
    ProjParams p{};
    p.r00 = static_cast<float>(R(0, 0)); p.r01 = static_cast<float>(R(0, 1));
    p.r02 = static_cast<float>(R(0, 2)); p.tx  = static_cast<float>(t(0));
    p.r10 = static_cast<float>(R(1, 0)); p.r11 = static_cast<float>(R(1, 1));
    p.r12 = static_cast<float>(R(1, 2)); p.ty  = static_cast<float>(t(1));
    p.r20 = static_cast<float>(R(2, 0)); p.r21 = static_cast<float>(R(2, 1));
    p.r22 = static_cast<float>(R(2, 2)); p.tz  = static_cast<float>(t(2));
    p.fx = static_cast<float>(K_rect(0, 0)); p.fy = static_cast<float>(K_rect(1, 1));
    p.cx = static_cast<float>(K_rect(0, 2)); p.cy = static_cast<float>(K_rect(1, 2));
    p.w = img_w; p.h = img_h;
    p.min_d = min_depth_m; p.max_d = max_depth_m;

    const int blocks = static_cast<int>((num_points + 255) / 256);
    projectLidarPointsKernel<<<blocks, 256, 0, stream>>>(d_points_W, num_points, p, d_zbuf);
  }

  const dim3 block(16, 16);
  const dim3 grid((img_w + 15) / 16, (img_h + 15) / 16);
  zbufToSparseDepthKernel<<<grid, block, 0, stream>>>(
      d_zbuf, img_w, img_h, min_depth_m, max_depth_m, d_sparse_depth, d_bgr_in, d_proj_bgr_out);
  return cudaGetLastError() == cudaSuccess;
}

}  // namespace depth
}  // namespace okvis
