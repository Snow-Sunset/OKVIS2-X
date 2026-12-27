// SPDX-License-Identifier: BSD-3-Clause
#include "Kernels.hpp"
#include <cuda_runtime.h>
#include <cmath>

namespace okvis::root {
namespace {
struct Buffer {
  void* ptr = nullptr;
  size_t capacity = 0;
  ~Buffer() { if (ptr) cudaFree(ptr); }
  bool reserve(size_t bytes) {
    if (bytes <= capacity) return true;
    if (ptr) cudaFree(ptr);
    ptr = nullptr;
    capacity = 0;
    if (cudaMalloc(&ptr, bytes + bytes / 4) != cudaSuccess) return false;
    capacity = bytes + bytes / 4;
    return true;
  }
};

__device__ void inverseRotation(const double* p, double R[9]) {
  double x = p[3], y = p[4], z = p[5], w = p[6];
  const double s = 2. / (x*x+y*y+z*z+w*w);
  R[0] = 1-s*(y*y+z*z); R[1] = s*(x*y+z*w); R[2] = s*(x*z-y*w);
  R[3] = s*(x*y-z*w); R[4] = 1-s*(x*x+z*z); R[5] = s*(y*z+x*w);
  R[6] = s*(x*z+y*w); R[7] = s*(y*z-x*w); R[8] = 1-s*(x*x+y*y);
}
__device__ double dot(const double* a, const double* b) {
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
__device__ void poseRow(double* out, const double* p, const double* j, double w) {
  for (int i = 0; i < 3; ++i) {
    const int u = (i+1)%3, v = (i+2)%3;
    out[i] = w*j[i];
    out[i+3] = p[u]*j[v]-p[v]*j[u];
  }
}

// One observation per thread. Match OKVIS's world-frame left perturbation,
// xyzw quaternion convention and homogeneous projection (including w < 0).
__global__ void projectBatch(const Observation* in, Projection* out, int count) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const Observation& o = in[index];
  Projection& result = out[index];
  double A[9], B[9], p[3], u[3], h[3];
  inverseRotation(o.pose, A);
  inverseRotation(o.extrinsics, B);
  const double w = o.point[3];
  for (int i=0; i<3; ++i) p[i] = o.point[i]-o.pose[i]*w;
  for (int i=0; i<3; ++i) u[i] = dot(A+3*i,p)-o.extrinsics[i]*w;
  for (int i=0; i<3; ++i) h[i] = dot(B+3*i,u)*(w < 0 ? -1. : 1.);
  const double iz = fabs(h[2]) < 1.e-12 ? NAN : 1./h[2];
  const double x = h[0]*iz, y = h[1]*iz, r = x*x+y*y;
  const double* k = o.camera;
  const double radial = 1.+r*(k[4]+k[5]*r), slope = 2.*k[4]+4.*k[5]*r;
  const double du = o.measurement[0]-k[2]-k[0]*(x*radial+2*k[6]*x*y+k[7]*(r+2*x*x));
  const double dv = o.measurement[1]-k[3]-k[1]*(y*radial+2*k[7]*x*y+k[6]*(r+2*y*y));
  const double xx = radial+x*x*slope+2*k[6]*y+6*k[7]*x;
  const double xy = x*y*slope+2*k[6]*x+2*k[7]*y;
  const double yy = radial+y*y*slope+6*k[6]*y+2*k[7]*x;
  for (int row=0; row<2; ++row) {
    const double a = o.weight[2*row], b = o.weight[2*row+1];
    result.residual[row] = a*du+b*dv;
    const double dx = (a*k[0]*xx+b*k[1]*xy)*iz;
    const double dy = (a*k[0]*xy+b*k[1]*yy)*iz;
    const double dz = -x*dx-y*dy;
    double js[3], jw[3];
    for (int i=0; i<3; ++i) js[i] = dx*B[i]+dy*B[3+i]+dz*B[6+i];
    for (int i=0; i<3; ++i) {
      jw[i] = js[0]*A[i]+js[1]*A[3+i]+js[2]*A[6+i];
      result.point[row*3+i] = -jw[i];
    }
    poseRow(result.pose+row*6,p,jw,w);
    poseRow(result.extrinsics+row*6,u,js,w);
  }
}

// One warp per landmark. Lane k owns the pivot for column k. Broadcast
// rotations with shuffles, including for tracks wider than a warp.
template<class T>
__global__ void qrBatch(const Tile* tiles, T* values, int count) {
  int index = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
  if (index >= count) return;
  const int lane = threadIdx.x % 32;
  const Tile t = tiles[index];
  T* base = values + t.offset;
  for (int k=0; k<3; ++k) {
    T* a = base+k*t.stride;
    for (int row=3; row<t.rows; ++row) {
      T* b = base+row*t.stride;
      const T v = __shfl_sync(0xffffffff, lane == k ? b[k] : T(0), k);
      if (v == 0) continue;
      const T u = __shfl_sync(0xffffffff, lane == k ? a[k] : T(0), k);
      const T norm = sqrt(u*u+v*v);
      const T c = u/norm, s = v/norm;
      for (int j=lane; j<t.stride; j+=32) {
        const T x = a[j], y = b[j];
        a[j] = j == k ? norm : c*x+s*y;
        b[j] = j == k ? 0 : c*y-s*x;
      }
      __syncwarp();
    }
  }
}
}  // namespace

struct Device::Storage {
  Buffer input, output;
  cudaStream_t stream = nullptr;
  Storage() { cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking); }
  ~Storage() { if (stream) cudaStreamDestroy(stream); }
  bool upload(const void* src, size_t size, Buffer& buf) {
    return stream && buf.reserve(size) &&
        cudaMemcpyAsync(buf.ptr, src, size, cudaMemcpyHostToDevice, stream) == cudaSuccess;
  }
  bool download(void* dst, size_t size) {
    return cudaGetLastError() == cudaSuccess &&
        cudaMemcpyAsync(dst, output.ptr, size, cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess;
  }
};
Device::Device() : storage_(new Storage) {}
Device::~Device() { delete storage_; }

bool Device::project(const Observation* input, Projection* output, size_t count) {
  if (!count) return true;
  auto& s = *storage_;
  if (!s.upload(input, count*sizeof(*input), s.input) ||
      !s.output.reserve(count*sizeof(*output))) return false;
  projectBatch<<<(count+127)/128,128,0,s.stream>>>(
      static_cast<Observation*>(s.input.ptr), static_cast<Projection*>(s.output.ptr), count);
  return s.download(output, count*sizeof(*output));
}

template<class T>
bool Device::eliminate(const Tile* tiles, size_t count, T* values, size_t elements) {
  if (!count) return true;
  auto& s = *storage_;
  if (!s.upload(tiles, count*sizeof(*tiles), s.input) ||
      !s.upload(values, elements*sizeof(T), s.output)) return false;
  qrBatch<<<(count+3)/4,128,0,s.stream>>>(
      static_cast<Tile*>(s.input.ptr), static_cast<T*>(s.output.ptr), count);
  return s.download(values, elements*sizeof(T));
}
template bool Device::eliminate(const Tile*, size_t, float*, size_t);
template bool Device::eliminate(const Tile*, size_t, double*, size_t);
}  // namespace okvis::root
