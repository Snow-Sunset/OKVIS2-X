// SPDX-License-Identifier: BSD-3-Clause
#include <okvis/CudaPoissonDepth.hpp>

#include <okvis/CudaImageOps.hpp>

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace okvis {
namespace depth {
namespace {

__device__ inline bool isHoldoutPixel(int x, int y, bool holdout_eval) {
  return holdout_eval && (((x + y) % 5) == 0);
}

__device__ inline float applyAffineDepth(float dm, float aff_a, float aff_b,
                                         float min_d, float max_d) {
  const float inv_d = aff_a / dm + aff_b;
  if (inv_d > 1e-5f) {
    return fminf(max_d, fmaxf(min_d, 1.0f / inv_d));
  }
  return fminf(max_d, fmaxf(min_d, dm));
}

__device__ inline float rgbDistSq(const float4& a, const float4& b) {
  if (a.w <= 0.5f || b.w <= 0.5f) return 0.0f;
  const float db = a.x - b.x;
  const float dg = a.y - b.y;
  const float dr = a.z - b.z;
  return db * db + dg * dg + dr * dr;
}

__device__ inline bool isMogeEdgePixel(const float* up_depth,
                                       int x, int y,
                                       int full_w, int full_h,
                                       float log_dm,
                                       float min_d, float max_d,
                                       float edge_grad_thresh) {
  if (edge_grad_thresh <= 0.0f) return false;
  const int xl = max(0, x - 2), xr = min(full_w - 1, x + 2);
  const int yu = max(0, y - 2), yd = min(full_h - 1, y + 2);
  const float dl = up_depth[y * full_w + xl];
  const float dr = up_depth[y * full_w + xr];
  const float du = up_depth[yu * full_w + x];
  const float dd = up_depth[yd * full_w + x];
  float max_g = 0.0f;
  if (dl > min_d && dl < max_d) max_g = fmaxf(max_g, fabsf(logf(dl) - log_dm));
  if (dr > min_d && dr < max_d) max_g = fmaxf(max_g, fabsf(logf(dr) - log_dm));
  if (du > min_d && du < max_d) max_g = fmaxf(max_g, fabsf(logf(du) - log_dm));
  if (dd > min_d && dd < max_d) max_g = fmaxf(max_g, fabsf(logf(dd) - log_dm));
  return max_g > edge_grad_thresh;
}

__global__ void accumDisparityAffineKernel(const float* up_depth,
                                           const float* sparse_depth,
                                           int full_w, int full_h,
                                           int sample_w, int sample_h,
                                           float min_d, float max_d,
                                           float edge_grad_thresh,
                                           bool holdout_eval,
                                           const float* affine_ab,
                                           bool use_huber,
                                           float* accum) {
  __shared__ float s_buf[6][256];
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;
  const int sample_n = sample_w * sample_h;

  const float prev_a = use_huber ? affine_ab[0] : 1.0f;
  const float prev_b = use_huber ? affine_ab[1] : 0.0f;

  float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f;
  if (idx < sample_n) {
    const int sy = idx / sample_w;
    const int sx = idx - sy * sample_w;
    const int x = sx * 2;
    const int y = sy * 2;
    const int pix = y * full_w + x;
    const float dm = up_depth[pix];
    const float ds = sparse_depth[pix];
    if (!isHoldoutPixel(x, y, holdout_eval) &&
        dm > min_d && dm < max_d && ds > min_d && ds < max_d) {
      if (!isMogeEdgePixel(up_depth, x, y, full_w, full_h, logf(dm),
                           min_d, max_d, edge_grad_thresh)) {
        const float px = 1.0f / dm;
        const float py = 1.0f / ds;
        float w = 1.0f;
        bool valid = true;
        if (use_huber) {
          const float pred = prev_a * px + prev_b;
          const float err = fabsf(pred - py);
          const float delta = fmaxf(0.015f, 0.12f * py);
          if (err > 4.0f * delta) {
            valid = false;
          } else if (err > delta) {
            w = delta / err;
          }
        }
        if (valid) {
          v0 = w * px * px;
          v1 = w * px;
          v2 = w;
          v3 = w * px * py;
          v4 = w * py;
          v5 = 1.0f;
        }
      }
    }
  }

  s_buf[0][tid] = v0; s_buf[1][tid] = v1; s_buf[2][tid] = v2;
  s_buf[3][tid] = v3; s_buf[4][tid] = v4; s_buf[5][tid] = v5;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      #pragma unroll
      for (int k = 0; k < 6; ++k) s_buf[k][tid] += s_buf[k][tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0 && s_buf[5][0] > 0.0f) {
    #pragma unroll
    for (int k = 0; k < 6; ++k) atomicAdd(&accum[k], s_buf[k][0]);
  }
}

__global__ void solveDisparityAffineKernel(const float* accum,
                                           float* affine_ab,
                                           bool is_first_iter) {
  if (is_first_iter) {
    affine_ab[0] = 1.0f;
    affine_ab[1] = 0.0f;
  }
  if (accum[5] < 4.0f) return;

  const double sxx = static_cast<double>(accum[0]);
  const double sx  = static_cast<double>(accum[1]);
  const double sw  = static_cast<double>(accum[2]);
  const double sxy = static_cast<double>(accum[3]);
  const double sy  = static_cast<double>(accum[4]);
  const double det = sxx * sw - sx * sx;
  if (det > 1e-10 * sw * sxx && sxx > 1e-12) {
    const double cand_a = (sxy * sw - sx * sy) / det;
    const double cand_b = (sxx * sy - sx * sxy) / det;
    if (cand_a > 0.05 && cand_a < 20.0 && fabs(cand_b) < 0.25) {
      affine_ab[0] = static_cast<float>(cand_a);
      affine_ab[1] = static_cast<float>(cand_b);
      return;
    }
  }
  if (sxx > 1e-12) {
    const double cand_a = sxy / sxx;
    if (cand_a > 0.05 && cand_a < 20.0) {
      affine_ab[0] = static_cast<float>(cand_a);
      affine_ab[1] = 0.0f;
    }
  }
}

__global__ void buildCoarseAnchorsKernel(const float* up_depth,
                                         const float* sparse_depth,
                                         const unsigned char* bgr_img,
                                         const float* affine_ab,
                                         int full_w, int full_h,
                                         int coarse_w, int coarse_h, int ds,
                                         float max_log_err,
                                         float edge_grad_thresh,
                                         float cauchy_scale,
                                         float min_d, float max_d,
                                         bool holdout_eval,
                                         float* coarse_rhs,
                                         float* coarse_w_buf,
                                         float* coarse_log_moge,
                                         float4* coarse_rgb) {
  const int cx = blockIdx.x * blockDim.x + threadIdx.x;
  const int cy = blockIdx.y * blockDim.y + threadIdx.y;
  if (cx >= coarse_w || cy >= coarse_h) return;

  const float aff_a = affine_ab[0];
  const float aff_b = affine_ab[1];

  float rhs_sum = 0.0f, w_sum = 0.0f;
  float log_m_sum = 0.0f, log_m_cnt = 0.0f;
  float b_sum = 0.0f, g_sum = 0.0f, r_sum = 0.0f, rgb_cnt = 0.0f;

  const int y0 = cy * ds, x0 = cx * ds;
  const int y1 = min(full_h, y0 + ds), x1 = min(full_w, x0 + ds);
  const float inv_c2 = 1.0f / fmaxf(cauchy_scale * cauchy_scale, 1e-4f);

  for (int y = y0; y < y1; ++y) {
    for (int x = x0; x < x1; ++x) {
      const int idx = y * full_w + x;
      if (bgr_img) {
        const std::size_t base = static_cast<std::size_t>(idx) * 3;
        b_sum += bgr_img[base + 0] * (1.0f / 255.0f);
        g_sum += bgr_img[base + 1] * (1.0f / 255.0f);
        r_sum += bgr_img[base + 2] * (1.0f / 255.0f);
        rgb_cnt += 1.0f;
      }

      const float dm = up_depth[idx];
      if (dm <= min_d || dm >= max_d) continue;
      const float log_dm = logf(dm);
      log_m_sum += log_dm;
      log_m_cnt += 1.0f;

      if (isHoldoutPixel(x, y, holdout_eval)) continue;
      const float sp = sparse_depth[idx];
      if (sp <= min_d || sp >= max_d) continue;

      if (isMogeEdgePixel(up_depth, x, y, full_w, full_h, log_dm,
                          min_d, max_d, edge_grad_thresh)) {
        continue;
      }

      const float d_aff = applyAffineDepth(dm, aff_a, aff_b, min_d, max_d);
      const float res = logf(sp) - logf(d_aff);
      if (fabsf(res) > max_log_err) continue;
      const float w_rob = 1.0f / (1.0f + res * res * inv_c2);
      rhs_sum += w_rob * res;
      w_sum += w_rob;
    }
  }

  const int cidx = cy * coarse_w + cx;
  coarse_log_moge[cidx] = (log_m_cnt > 0.0f) ? (log_m_sum / log_m_cnt) : -100.0f;
  coarse_rgb[cidx] = (rgb_cnt > 0.0f)
      ? make_float4(b_sum / rgb_cnt, g_sum / rgb_cnt, r_sum / rgb_cnt, 1.0f)
      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  coarse_rhs[cidx] = (w_sum > 1e-6f) ? (rhs_sum / w_sum) : 0.0f;
  coarse_w_buf[cidx] = (w_sum > 1e-6f) ? fminf(2.0f, w_sum) : 0.0f;
}

__global__ void downsampleCoarseToL2Kernel(const float* l1_rhs,
                                           const float* l1_w,
                                           const float* l1_log_moge,
                                           const float4* l1_rgb,
                                           int l1_w_dim, int l1_h_dim,
                                           int l2_w_dim, int l2_h_dim,
                                           float* l2_rhs,
                                           float* l2_w,
                                           float* l2_log_moge,
                                           float4* l2_rgb) {
  const int x2 = blockIdx.x * blockDim.x + threadIdx.x;
  const int y2 = blockIdx.y * blockDim.y + threadIdx.y;
  if (x2 >= l2_w_dim || y2 >= l2_h_dim) return;

  float rhs_sum = 0.0f, w_sum = 0.0f;
  float lm_sum = 0.0f, lm_cnt = 0.0f;
  float b_sum = 0.0f, g_sum = 0.0f, r_sum = 0.0f, rgb_cnt = 0.0f;

  const int x0 = x2 * 4, y0 = y2 * 4;
  const int x1 = min(l1_w_dim, x0 + 4), y1 = min(l1_h_dim, y0 + 4);
  for (int y = y0; y < y1; ++y) {
    for (int x = x0; x < x1; ++x) {
      const int idx = y * l1_w_dim + x;
      const float w = l1_w[idx];
      if (w > 1e-6f) { rhs_sum += w * l1_rhs[idx]; w_sum += w; }
      const float lm = l1_log_moge[idx];
      if (lm > -50.0f) { lm_sum += lm; lm_cnt += 1.0f; }
      const float4 c = l1_rgb[idx];
      if (c.w > 0.5f) { b_sum += c.x; g_sum += c.y; r_sum += c.z; rgb_cnt += 1.0f; }
    }
  }

  const int idx2 = y2 * l2_w_dim + x2;
  l2_rhs[idx2] = (w_sum > 1e-6f) ? (rhs_sum / w_sum) : 0.0f;
  l2_w[idx2] = (w_sum > 1e-6f) ? fminf(2.0f, w_sum) : 0.0f;
  l2_log_moge[idx2] = (lm_cnt > 0.0f) ? (lm_sum / lm_cnt) : -100.0f;
  l2_rgb[idx2] = (rgb_cnt > 0.0f)
      ? make_float4(b_sum / rgb_cnt, g_sum / rgb_cnt, r_sum / rgb_cnt, 1.0f)
      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

__global__ void upsampleL2ToCoarseKernel(const float* l2_delta,
                                         const float* l2_log_moge,
                                         const float4* l2_rgb,
                                         const float* l1_log_moge,
                                         const float4* l1_rgb,
                                         int l1_w_dim, int l1_h_dim,
                                         int l2_w_dim, int l2_h_dim,
                                         float inv_two_sigma_d2,
                                         float inv_two_sigma_c2,
                                         float* l1_delta) {
  const int x1 = blockIdx.x * blockDim.x + threadIdx.x;
  const int y1 = blockIdx.y * blockDim.y + threadIdx.y;
  if (x1 >= l1_w_dim || y1 >= l1_h_dim) return;

  const int idx1 = y1 * l1_w_dim + x1;
  const float lm1 = l1_log_moge[idx1];
  const float4 rgb1 = l1_rgb[idx1];

  const float sx = (x1 + 0.5f) * (static_cast<float>(l2_w_dim) / l1_w_dim) - 0.5f;
  const float sy = (y1 + 0.5f) * (static_cast<float>(l2_h_dim) / l1_h_dim) - 0.5f;
  const int x0 = max(0, min(l2_w_dim - 1, static_cast<int>(floorf(sx))));
  const int y0 = max(0, min(l2_h_dim - 1, static_cast<int>(floorf(sy))));
  const int xb = min(l2_w_dim - 1, x0 + 1);
  const int yb = min(l2_h_dim - 1, y0 + 1);
  const float wx = fminf(1.0f, fmaxf(0.0f, sx - x0));
  const float wy = fminf(1.0f, fmaxf(0.0f, sy - y0));

  const int c00 = y0 * l2_w_dim + x0;
  const int c10 = y0 * l2_w_dim + xb;
  const int c01 = yb * l2_w_dim + x0;
  const int c11 = yb * l2_w_dim + xb;

  auto jbuW = [&](int cid, float sw) -> float {
    float exp_arg = 0.0f;
    const float lm2 = l2_log_moge[cid];
    if (lm1 > -50.0f && lm2 > -50.0f) {
      const float dd = lm1 - lm2;
      exp_arg += dd * dd * inv_two_sigma_d2;
    }
    exp_arg += rgbDistSq(rgb1, l2_rgb[cid]) * inv_two_sigma_c2;
    return sw * expf(-exp_arg);
  };

  const float w00 = jbuW(c00, (1.0f - wx) * (1.0f - wy));
  const float w10 = jbuW(c10, wx * (1.0f - wy));
  const float w01 = jbuW(c01, (1.0f - wx) * wy);
  const float w11 = jbuW(c11, wx * wy);
  const float wt = w00 + w10 + w01 + w11;

  if (wt > 1e-6f) {
    l1_delta[idx1] = (w00 * l2_delta[c00] + w10 * l2_delta[c10] +
                      w01 * l2_delta[c01] + w11 * l2_delta[c11]) / wt;
  } else {
    l1_delta[idx1] = (l2_delta[c00] * (1.0f - wx) + l2_delta[c10] * wx) * (1.0f - wy) +
                     (l2_delta[c01] * (1.0f - wx) + l2_delta[c11] * wx) * wy;
  }
}

__global__ void poissonSorKernel(float* delta,
                                 const float* rhs,
                                 const float* weight,
                                 const float* coarse_log_moge,
                                 const float4* coarse_rgb,
                                 int w, int h,
                                 float lambda, float omega,
                                 float inv_two_sigma_d2,
                                 float inv_two_sigma_c2,
                                 int parity) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= w || y >= h || ((x + y) & 1) != parity) return;

  const int idx = y * w + x;
  const float log_c = coarse_log_moge[idx];
  const float4 rgb_c = coarse_rgb[idx];
  float nb_sum = 0.0f, nb_w_sum = 0.0f;

  auto accumNb = [&](int nb_idx) {
    float exp_arg = 0.0f;
    const float log_n = coarse_log_moge[nb_idx];
    if (log_c > -50.0f && log_n > -50.0f) {
      const float diff = log_c - log_n;
      exp_arg += diff * diff * inv_two_sigma_d2;
    }
    exp_arg += rgbDistSq(rgb_c, coarse_rgb[nb_idx]) * inv_two_sigma_c2;
    const float w_edge = expf(-exp_arg);
    nb_sum += w_edge * delta[nb_idx];
    nb_w_sum += w_edge;
  };

  if (x > 0) accumNb(idx - 1);
  if (x + 1 < w) accumNb(idx + 1);
  if (y > 0) accumNb(idx - w);
  if (y + 1 < h) accumNb(idx + w);

  const float lw = lambda * weight[idx];
  const float diag = nb_w_sum + lw + 1e-4f;
  const float gs_val = (nb_sum + lw * rhs[idx]) / diag;
  delta[idx] = (1.0f - omega) * delta[idx] + omega * gs_val;
}

__global__ void applyLogCorrectionKernel(const float* up_depth,
                                         const unsigned char* up_mask,
                                         const unsigned char* bgr_img,
                                         const float* coarse_delta,
                                         const float* coarse_log_moge,
                                         const float4* coarse_rgb,
                                         const float* affine_ab,
                                         int full_w, int full_h,
                                         int coarse_w, int coarse_h,
                                         float inv_two_sigma_d2,
                                         float inv_two_sigma_c2,
                                         float min_d, float max_d,
                                         float* out_depth,
                                         unsigned char* out_mask) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= full_w || y >= full_h) return;

  const float aff_a = affine_ab[0];
  const float aff_b = affine_ab[1];

  const int idx = y * full_w + x;
  const float dm = up_depth[idx];
  if (dm <= min_d || (up_mask && up_mask[idx] == 0)) {
    out_depth[idx] = 0.0f;
    out_mask[idx] = 0;
    return;
  }

  const float log_dm = logf(dm);
  float4 rgb_f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (bgr_img) {
    const std::size_t base = static_cast<std::size_t>(idx) * 3;
    rgb_f = make_float4(bgr_img[base + 0] * (1.0f / 255.0f),
                        bgr_img[base + 1] * (1.0f / 255.0f),
                        bgr_img[base + 2] * (1.0f / 255.0f), 1.0f);
  }

  const float sx = (x + 0.5f) * (static_cast<float>(coarse_w) / full_w) - 0.5f;
  const float sy = (y + 0.5f) * (static_cast<float>(coarse_h) / full_h) - 0.5f;
  const int x0 = max(0, min(coarse_w - 1, static_cast<int>(floorf(sx))));
  const int y0 = max(0, min(coarse_h - 1, static_cast<int>(floorf(sy))));
  const int x1 = min(coarse_w - 1, x0 + 1);
  const int y1 = min(coarse_h - 1, y0 + 1);
  const float wx = fminf(1.0f, fmaxf(0.0f, sx - x0));
  const float wy = fminf(1.0f, fmaxf(0.0f, sy - y0));

  const int c00 = y0 * coarse_w + x0;
  const int c10 = y0 * coarse_w + x1;
  const int c01 = y1 * coarse_w + x0;
  const int c11 = y1 * coarse_w + x1;

  auto jbuWeight = [&](int cidx, float spatial_w) -> float {
    float exp_arg = 0.0f;
    const float log_c = coarse_log_moge[cidx];
    if (log_c <= -50.0f) return spatial_w * 1e-3f;
    const float diff = log_dm - log_c;
    exp_arg += diff * diff * inv_two_sigma_d2;
    exp_arg += rgbDistSq(rgb_f, coarse_rgb[cidx]) * inv_two_sigma_c2;
    return spatial_w * expf(-exp_arg);
  };

  const float w00 = jbuWeight(c00, (1.0f - wx) * (1.0f - wy));
  const float w10 = jbuWeight(c10, wx * (1.0f - wy));
  const float w01 = jbuWeight(c01, (1.0f - wx) * wy);
  const float w11 = jbuWeight(c11, wx * wy);
  const float w_tot = w00 + w10 + w01 + w11;

  float delta = 0.0f;
  if (w_tot > 1e-6f) {
    delta = (w00 * coarse_delta[c00] + w10 * coarse_delta[c10] +
             w01 * coarse_delta[c01] + w11 * coarse_delta[c11]) / w_tot;
  } else {
    delta = (coarse_delta[c00] * (1.0f - wx) + coarse_delta[c10] * wx) * (1.0f - wy) +
            (coarse_delta[c01] * (1.0f - wx) + coarse_delta[c11] * wx) * wy;
  }

  const float d_aff = applyAffineDepth(dm, aff_a, aff_b, min_d, max_d);
  const float corr_log = fminf(1.5f, fmaxf(-1.5f, delta));
  const float corrected = d_aff * expf(corr_log);
  out_depth[idx] = fminf(max_d, fmaxf(min_d, corrected));
  out_mask[idx] = 255;
}

__global__ void accumDepthErrorKernel(const float* raw_depth,
                                      const float* corr_depth,
                                      const float* sparse_lidar,
                                      int full_w, int full_h,
                                      float min_d, float max_d,
                                      bool holdout_eval,
                                      float* err_stats) {
  __shared__ float s_buf[12][256];
  const int tid = threadIdx.x;
  const int idx = blockIdx.x * blockDim.x + tid;
  const int num_pixels = full_w * full_h;

  float vals[12] = {0};
  if (idx < num_pixels) {
    const float dl = sparse_lidar[idx];
    const float dr = raw_depth[idx];
    const float dc = corr_depth[idx];
    if (dl > min_d && dl < max_d && dr > min_d && dr < max_d && dc > min_d && dc < max_d) {
      const int y = idx / full_w;
      const int x = idx - y * full_w;
      const int off = isHoldoutPixel(x, y, holdout_eval) ? 6 : 0;
      const float er = dr - dl;
      const float ec = dc - dl;
      vals[off + 0] = er * er;
      vals[off + 1] = fabsf(er);
      vals[off + 2] = ec * ec;
      vals[off + 3] = fabsf(ec);
      vals[off + 4] = fabsf(ec) / dl;
      vals[off + 5] = 1.0f;
    }
  }

  #pragma unroll
  for (int k = 0; k < 12; ++k) s_buf[k][tid] = vals[k];
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      #pragma unroll
      for (int k = 0; k < 12; ++k) s_buf[k][tid] += s_buf[k][tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    if (s_buf[5][0] > 0.0f) {
      #pragma unroll
      for (int k = 0; k < 6; ++k) atomicAdd(&err_stats[k], s_buf[k][0]);
    }
    if (s_buf[11][0] > 0.0f) {
      #pragma unroll
      for (int k = 6; k < 12; ++k) atomicAdd(&err_stats[k], s_buf[k][0]);
    }
  }
}

}  // namespace

CudaPoissonDepthCorrector::~CudaPoissonDepthCorrector() { release(); }

bool CudaPoissonDepthCorrector::init(int full_w, int full_h, const Config& config, int gpu_id) {
  release();
  config_ = config;
  gpu_id_ = gpu_id;
  full_w_ = full_w;
  full_h_ = full_h;
  const int ds = (config_.solver_downsample >= 1) ? config_.solver_downsample : 4;
  coarse_w_ = (full_w_ + ds - 1) / ds;
  coarse_h_ = (full_h_ + ds - 1) / ds;
  l2_w_ = std::max(1, (coarse_w_ + 3) / 4);
  l2_h_ = std::max(1, (coarse_h_ + 3) / 4);

  if (cudaSetDevice(gpu_id_) != cudaSuccess) return false;

  const std::size_t full_n = static_cast<std::size_t>(full_w_) * full_h_;
  const std::size_t coarse_n = static_cast<std::size_t>(coarse_w_) * coarse_h_;
  const std::size_t l2_n = static_cast<std::size_t>(l2_w_) * l2_h_;

  if (cudaMalloc(&d_up_depth_, full_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_up_mask_, full_n * sizeof(unsigned char)) != cudaSuccess ||
      cudaMalloc(&d_zbuf_, full_n * sizeof(unsigned long long)) != cudaSuccess ||
      cudaMalloc(&d_sparse_depth_, full_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_coarse_rhs_, coarse_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_coarse_w_, coarse_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_coarse_delta_, coarse_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_coarse_log_moge_, coarse_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_coarse_rgb_, coarse_n * sizeof(float4)) != cudaSuccess ||
      cudaMalloc(&d_l2_rhs_, l2_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_l2_w_, l2_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_l2_delta_, l2_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_l2_log_moge_, l2_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_l2_rgb_, l2_n * sizeof(float4)) != cudaSuccess ||
      cudaMalloc(&d_affine_accum_, 6U * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_affine_ab_, 2U * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_err_stats_, 12U * sizeof(float)) != cudaSuccess ||
      cudaHostAlloc(&h_pinned_stats_, 14U * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
      cudaMalloc(&d_out_depth_, full_n * sizeof(float)) != cudaSuccess ||
      cudaMalloc(&d_out_mask_, full_n * sizeof(unsigned char)) != cudaSuccess ||
      cudaMalloc(&d_out_proj_, full_n * 3U * sizeof(unsigned char)) != cudaSuccess) {
    release();
    return false;
  }

  // Capture 2-level SOR pyramid into a CUDA Graph to eliminate ~120 kernel launches per frame.
  cudaStream_t cap_stream = nullptr;
  if (cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking) == cudaSuccess) {
    if (cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
      const dim3 block(16, 16);
      const dim3 l2grid((l2_w_ + 15) / 16, (l2_h_ + 15) / 16);
      const dim3 cgrid((coarse_w_ + 15) / 16, (coarse_h_ + 15) / 16);
      const float sigma_d = std::max(config_.bilateral_sigma_log, 1e-3f);
      const float sigma_c = std::max(config_.bilateral_sigma_rgb, 1e-3f);
      const float inv_two_sigma_d2 = 1.0f / (2.0f * sigma_d * sigma_d);
      const float inv_two_sigma_c2 = 1.0f / (2.0f * sigma_c * sigma_c);

      downsampleCoarseToL2Kernel<<<l2grid, block, 0, cap_stream>>>(
          d_coarse_rhs_, d_coarse_w_, d_coarse_log_moge_, d_coarse_rgb_,
          coarse_w_, coarse_h_, l2_w_, l2_h_,
          d_l2_rhs_, d_l2_w_, d_l2_log_moge_, d_l2_rgb_);
      cudaMemsetAsync(d_l2_delta_, 0, l2_n * sizeof(float), cap_stream);
      for (int it = 0; it < config_.l2_iters; ++it) {
        poissonSorKernel<<<l2grid, block, 0, cap_stream>>>(
            d_l2_delta_, d_l2_rhs_, d_l2_w_, d_l2_log_moge_, d_l2_rgb_,
            l2_w_, l2_h_, config_.lambda, config_.sor_omega,
            inv_two_sigma_d2, inv_two_sigma_c2, 0);
        poissonSorKernel<<<l2grid, block, 0, cap_stream>>>(
            d_l2_delta_, d_l2_rhs_, d_l2_w_, d_l2_log_moge_, d_l2_rgb_,
            l2_w_, l2_h_, config_.lambda, config_.sor_omega,
            inv_two_sigma_d2, inv_two_sigma_c2, 1);
      }
      upsampleL2ToCoarseKernel<<<cgrid, block, 0, cap_stream>>>(
          d_l2_delta_, d_l2_log_moge_, d_l2_rgb_,
          d_coarse_log_moge_, d_coarse_rgb_,
          coarse_w_, coarse_h_, l2_w_, l2_h_,
          inv_two_sigma_d2, inv_two_sigma_c2, d_coarse_delta_);
      for (int it = 0; it < config_.max_iters; ++it) {
        poissonSorKernel<<<cgrid, block, 0, cap_stream>>>(
            d_coarse_delta_, d_coarse_rhs_, d_coarse_w_, d_coarse_log_moge_, d_coarse_rgb_,
            coarse_w_, coarse_h_, config_.lambda, config_.sor_omega,
            inv_two_sigma_d2, inv_two_sigma_c2, 0);
        poissonSorKernel<<<cgrid, block, 0, cap_stream>>>(
            d_coarse_delta_, d_coarse_rhs_, d_coarse_w_, d_coarse_log_moge_, d_coarse_rgb_,
            coarse_w_, coarse_h_, config_.lambda, config_.sor_omega,
            inv_two_sigma_d2, inv_two_sigma_c2, 1);
      }
      cudaGraph_t graph = nullptr;
      if (cudaStreamEndCapture(cap_stream, &graph) == cudaSuccess && graph != nullptr) {
        cudaGraphInstantiate(&sor_graph_exec_, graph, nullptr, nullptr, 0);
        cudaGraphDestroy(graph);
      }
    }
    cudaStreamDestroy(cap_stream);
  }

  inited_ = true;
  return true;
}

void CudaPoissonDepthCorrector::release() {
  if (sor_graph_exec_) { cudaGraphExecDestroy(sor_graph_exec_); sor_graph_exec_ = nullptr; }
  auto freeDev = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
  freeDev(d_up_depth_);
  freeDev(d_up_mask_);
  freeDev(d_zbuf_);
  freeDev(d_sparse_depth_);
  freeDev(d_coarse_rhs_);
  freeDev(d_coarse_w_);
  freeDev(d_coarse_delta_);
  freeDev(d_coarse_log_moge_);
  freeDev(d_coarse_rgb_);
  freeDev(d_l2_rhs_);
  freeDev(d_l2_w_);
  freeDev(d_l2_delta_);
  freeDev(d_l2_log_moge_);
  freeDev(d_l2_rgb_);
  freeDev(d_affine_accum_);
  freeDev(d_affine_ab_);
  freeDev(d_err_stats_);
  freeDev(d_out_depth_);
  freeDev(d_out_mask_);
  freeDev(d_out_proj_);
  if (h_pinned_stats_) { cudaFreeHost(h_pinned_stats_); h_pinned_stats_ = nullptr; }
  inited_ = false;
}

bool CudaPoissonDepthCorrector::correct(const float* d_moge_depth,
                                        const unsigned char* d_moge_mask,
                                        int moge_w, int moge_h,
                                        const unsigned char* d_rect_bgr,
                                        const float4* d_lidar_points_W,
                                        std::size_t num_lidar_points,
                                        const Eigen::Isometry3d& T_WC,
                                        const Eigen::Matrix3d& K_rect,
                                        bool has_pose_and_lidar,
                                        bool make_proj_img,
                                        bool compute_metrics,
                                        cudaStream_t stream,
                                        Output& out) {
  if (!inited_ || !d_moge_depth) return false;
  cudaSetDevice(gpu_id_);

  // 1. Upsample raw MoGe depth to full rectified image resolution.
  if (!upsampleDepthBilinearGpu(d_moge_depth, d_moge_mask, moge_w, moge_h,
                                d_up_depth_, d_up_mask_, full_w_, full_h_, stream)) {
    return false;
  }

  out = Output{};
  out.d_raw_depth = d_up_depth_;

  if (!has_pose_and_lidar || !d_lidar_points_W || num_lidar_points == 0) {
    out.d_corr_depth = d_up_depth_;
    out.d_corr_mask = d_up_mask_;
    out.lidar_corrected = false;
    return true;
  }

  // 2. Project local LiDAR map to rectified image with 64-bit Z-buffer + occlusion check.
  unsigned char* proj_dst = make_proj_img ? d_out_proj_ : nullptr;
  if (!projectLidarMapToImageGpu(d_lidar_points_W, num_lidar_points, T_WC, K_rect,
                                 full_w_, full_h_, config_.min_depth_m, config_.max_depth_m,
                                 d_zbuf_, d_sparse_depth_, d_rect_bgr, proj_dst, stream)) {
    return false;
  }

  // 3. Three-pass Huber-IRLS inverse-depth global affine alignment on GPU.
  const int sample_w = (full_w_ + 1) / 2;
  const int sample_h = (full_h_ + 1) / 2;
  const int sample_blocks = (sample_w * sample_h + 255) / 256;
  for (int iter = 0; iter < 3; ++iter) {
    cudaMemsetAsync(d_affine_accum_, 0, 6U * sizeof(float), stream);
    accumDisparityAffineKernel<<<sample_blocks, 256, 0, stream>>>(
        d_up_depth_, d_sparse_depth_, full_w_, full_h_, sample_w, sample_h,
        config_.min_depth_m, config_.max_depth_m, config_.edge_grad_thresh,
        config_.holdout_eval, d_affine_ab_, iter > 0, d_affine_accum_);
    solveDisparityAffineKernel<<<1, 1, 0, stream>>>(d_affine_accum_, d_affine_ab_, iter == 0);
  }

  // 4. Two-level edge-aware RGB+depth Poisson solve + JBU upsampling.
  const dim3 block(16, 16);
  const dim3 cgrid((coarse_w_ + 15) / 16, (coarse_h_ + 15) / 16);
  const dim3 fgrid((full_w_ + 15) / 16, (full_h_ + 15) / 16);
  const float sigma_d = std::max(config_.bilateral_sigma_log, 1e-3f);
  const float sigma_c = std::max(config_.bilateral_sigma_rgb, 1e-3f);
  const float inv_two_sigma_d2 = 1.0f / (2.0f * sigma_d * sigma_d);
  const float inv_two_sigma_c2 = 1.0f / (2.0f * sigma_c * sigma_c);

  buildCoarseAnchorsKernel<<<cgrid, block, 0, stream>>>(
      d_up_depth_, d_sparse_depth_, d_rect_bgr, d_affine_ab_,
      full_w_, full_h_, coarse_w_, coarse_h_, config_.solver_downsample,
      config_.max_log_err, config_.edge_grad_thresh, config_.cauchy_scale,
      config_.min_depth_m, config_.max_depth_m, config_.holdout_eval,
      d_coarse_rhs_, d_coarse_w_, d_coarse_log_moge_, d_coarse_rgb_);

  if (sor_graph_exec_ != nullptr) {
    cudaGraphLaunch(sor_graph_exec_, stream);
  } else {
    const dim3 l2grid((l2_w_ + 15) / 16, (l2_h_ + 15) / 16);
    const std::size_t l2_n = static_cast<std::size_t>(l2_w_) * l2_h_;
    downsampleCoarseToL2Kernel<<<l2grid, block, 0, stream>>>(
        d_coarse_rhs_, d_coarse_w_, d_coarse_log_moge_, d_coarse_rgb_,
        coarse_w_, coarse_h_, l2_w_, l2_h_,
        d_l2_rhs_, d_l2_w_, d_l2_log_moge_, d_l2_rgb_);
    cudaMemsetAsync(d_l2_delta_, 0, l2_n * sizeof(float), stream);
    for (int it = 0; it < config_.l2_iters; ++it) {
      poissonSorKernel<<<l2grid, block, 0, stream>>>(
          d_l2_delta_, d_l2_rhs_, d_l2_w_, d_l2_log_moge_, d_l2_rgb_,
          l2_w_, l2_h_, config_.lambda, config_.sor_omega,
          inv_two_sigma_d2, inv_two_sigma_c2, 0);
      poissonSorKernel<<<l2grid, block, 0, stream>>>(
          d_l2_delta_, d_l2_rhs_, d_l2_w_, d_l2_log_moge_, d_l2_rgb_,
          l2_w_, l2_h_, config_.lambda, config_.sor_omega,
          inv_two_sigma_d2, inv_two_sigma_c2, 1);
    }
    upsampleL2ToCoarseKernel<<<cgrid, block, 0, stream>>>(
        d_l2_delta_, d_l2_log_moge_, d_l2_rgb_,
        d_coarse_log_moge_, d_coarse_rgb_,
        coarse_w_, coarse_h_, l2_w_, l2_h_,
        inv_two_sigma_d2, inv_two_sigma_c2, d_coarse_delta_);
    for (int it = 0; it < config_.max_iters; ++it) {
      poissonSorKernel<<<cgrid, block, 0, stream>>>(
          d_coarse_delta_, d_coarse_rhs_, d_coarse_w_, d_coarse_log_moge_, d_coarse_rgb_,
          coarse_w_, coarse_h_, config_.lambda, config_.sor_omega,
          inv_two_sigma_d2, inv_two_sigma_c2, 0);
      poissonSorKernel<<<cgrid, block, 0, stream>>>(
          d_coarse_delta_, d_coarse_rhs_, d_coarse_w_, d_coarse_log_moge_, d_coarse_rgb_,
          coarse_w_, coarse_h_, config_.lambda, config_.sor_omega,
          inv_two_sigma_d2, inv_two_sigma_c2, 1);
    }
  }

  applyLogCorrectionKernel<<<fgrid, block, 0, stream>>>(
      d_up_depth_, d_up_mask_, d_rect_bgr,
      d_coarse_delta_, d_coarse_log_moge_, d_coarse_rgb_, d_affine_ab_,
      full_w_, full_h_, coarse_w_, coarse_h_,
      inv_two_sigma_d2, inv_two_sigma_c2,
      config_.min_depth_m, config_.max_depth_m,
      d_out_depth_, d_out_mask_);

  // 5. Evaluate anchor + hold-out RMSE/MAE/AbsRel and copy affine_ab.
  if (compute_metrics) {
    const int full_n = full_w_ * full_h_;
    const int full_blocks = (full_n + 255) / 256;
    cudaMemsetAsync(d_err_stats_, 0, 12U * sizeof(float), stream);
    accumDepthErrorKernel<<<full_blocks, 256, 0, stream>>>(
        d_up_depth_, d_out_depth_, d_sparse_depth_, full_w_, full_h_,
        config_.min_depth_m, config_.max_depth_m, config_.holdout_eval, d_err_stats_);
    cudaMemcpyAsync(h_pinned_stats_, d_err_stats_, 12U * sizeof(float),
                    cudaMemcpyDeviceToHost, stream);
  }
  cudaMemcpyAsync(h_pinned_stats_ + 12, d_affine_ab_, 2U * sizeof(float),
                  cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);

  out.d_corr_depth = d_out_depth_;
  out.d_corr_mask = d_out_mask_;
  out.d_proj_bgr = proj_dst;
  out.lidar_corrected = true;
  out.affine_a = h_pinned_stats_[12];
  out.affine_b = h_pinned_stats_[13];

  if (compute_metrics) {
    if (h_pinned_stats_[5] >= 1.0f) {
      const float inv_n = 1.0f / h_pinned_stats_[5];
      out.metrics.valid_points = static_cast<int>(h_pinned_stats_[5]);
      out.metrics.raw_rmse_m = std::sqrt(h_pinned_stats_[0] * inv_n);
      out.metrics.raw_mae_m = h_pinned_stats_[1] * inv_n;
      out.metrics.corr_rmse_m = std::sqrt(h_pinned_stats_[2] * inv_n);
      out.metrics.corr_mae_m = h_pinned_stats_[3] * inv_n;
      out.metrics.corr_abs_rel = h_pinned_stats_[4] * inv_n;
    }
    if (h_pinned_stats_[11] >= 1.0f) {
      const float inv_h = 1.0f / h_pinned_stats_[11];
      out.metrics.holdout_points = static_cast<int>(h_pinned_stats_[11]);
      out.metrics.holdout_raw_rmse_m = std::sqrt(h_pinned_stats_[6] * inv_h);
      out.metrics.holdout_raw_mae_m = h_pinned_stats_[7] * inv_h;
      out.metrics.holdout_corr_rmse_m = std::sqrt(h_pinned_stats_[8] * inv_h);
      out.metrics.holdout_corr_mae_m = h_pinned_stats_[9] * inv_h;
      out.metrics.holdout_corr_abs_rel = h_pinned_stats_[10] * inv_h;
    }
  }

  return cudaGetLastError() == cudaSuccess;
}

}  // namespace depth
}  // namespace okvis
