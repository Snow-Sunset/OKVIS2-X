// SPDX-License-Identifier: BSD-3-Clause
#include "VioCuda.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>

namespace okvis::vio_cuda {
namespace {
template<class T> struct Storage {
  T* host = nullptr;
  T* device = nullptr;
  size_t capacity = 0;
  ~Storage() { clear(); }
  void clear() {
    if (host) cudaFreeHost(host);
    if (device) cudaFree(device);
    host = device = nullptr;
    capacity = 0;
  }
  bool reserve(size_t n) {
    if (capacity >= n) return true;
    clear();
    if (cudaMallocHost(&host, n*sizeof(T)) != cudaSuccess ||
        cudaMalloc(&device, n*sizeof(T)) != cudaSuccess) {
      clear();
      return false;
    }
    capacity = n;
    return true;
  }
  bool read(size_t n, cudaStream_t stream) {
    return cudaMemcpyAsync(host,device,n*sizeof(T),cudaMemcpyDeviceToHost,stream)==cudaSuccess;
  }
  bool write(size_t n, cudaStream_t stream) {
    return cudaMemcpyAsync(device,host,n*sizeof(T),cudaMemcpyHostToDevice,stream)==cudaSuccess;
  }
};
struct Event {
  cudaEvent_t done = nullptr;
  ~Event() { if (done) cudaEventDestroy(done); }
};
struct Axis { int lo, hi, w0, w1; };
// OpenCV's INTER_AREA uses its fixed-point bilinear path when one axis grows.
Axis areaAxis(int i, int src, int dst) {
  const double inv = double(dst)/src;
  const int a = std::min(int(std::floor(i*(1./inv))), src-1);
  float f = float(i+1-(a+1)*inv);
  f = f<=0 ? 0 : f-std::floor(f);
  return {a,std::min(a+1,src-1),int(std::lrint((1.f-f)*2048)),int(std::lrint(f*2048))};
}
__global__ void resizeGray(const unsigned char* src, int stride, float* out,
                           int w, int h, const Axis* axes) {
  const int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
  if (x>=w || y>=h) return;
  const Axis u=axes[x], v=axes[w+y];
  const auto* a=src+v.lo*stride;
  const auto* b=src+v.hi*stride;
  const int top=(u.w0*a[u.lo]+u.w1*a[u.hi])>>4;
  const int bottom=(u.w0*b[u.lo]+u.w1*b[u.hi])>>4;
  out[y*w+x]=float((((top*v.w0)>>16)+((bottom*v.w1)>>16)+2)>>2);
}
// Use the same strict threshold and first-index tie breaking as mutualAssignments.
__global__ void rowBest(const float* scores, int rows, int cols, int stride,
                        float threshold, Match* result) {
  int i=blockIdx.x;
  __shared__ float values[128];
  __shared__ int indices[128];
  int lane=threadIdx.x, best=-1;
  float maximum=threshold;
  for(int j=lane;j<cols;j+=blockDim.x) {
    float s=scores[i*stride+j];
    if(s>maximum && s<=1.f) { maximum=s; best=j; }
  }
  values[lane]=maximum;
  indices[lane]=best;
  for(int d=64;d;d>>=1) {
    __syncthreads();
    if(lane<d && (values[lane+d]>values[lane] ||
        (values[lane+d]==values[lane] && indices[lane+d]<indices[lane]))) {
      values[lane]=values[lane+d];
      indices[lane]=indices[lane+d];
    }
  }
  __syncthreads();
  best=indices[0];
  if(best<0) {
    if(!lane) result[i]={-1,0};
    return;
  }
  int reject=0;
  for(int k=lane;k<rows;k+=blockDim.x) {
    const float t=scores[k*stride+best];
    reject |= t<=1.f && (t>values[0] || (t==values[0] && k<i));
  }
  const int invalid=__syncthreads_or(reject);
  if(!lane) result[i]={invalid ? -1 : best,1.f-values[0]};
}
}  // namespace
bool wait(cudaStream_t stream) {
  static thread_local Event event;
  if ((!event.done && cudaEventCreateWithFlags(&event.done,
        cudaEventDisableTiming|cudaEventBlockingSync)!=cudaSuccess) ||
      cudaEventRecord(event.done,stream)!=cudaSuccess)
    return cudaStreamSynchronize(stream)==cudaSuccess;
  return cudaEventSynchronize(event.done)==cudaSuccess;
}
bool prepare(const unsigned char* src,size_t step,int w,int h,float* dst,
             int width,int height,cudaStream_t stream) {
  if (!src || !dst || width <= 0 || height <= 0 || w <= 0 || h <= 0 || step < size_t(w))
    return false;
  // OpenCV uses true area integration whenever neither dimension grows.
  if (w >= width && h >= height && (w != width || h != height)) return false;
  static thread_local Storage<unsigned char> pixels;
  static thread_local Storage<Axis> axes;
  static thread_local int sw=0,sh=0,dw=0,dh=0;
  if(!pixels.reserve(size_t(w)*h) || !axes.reserve(width+height)) return false;
  if(sw!=w || sh!=h || dw!=width || dh!=height) {
    sw = 0;  // Failed uploads invalidate the previous cached calibration.
    for(int i=0;i<width;++i) axes.host[i]=areaAxis(i,w,width);
    for(int i=0;i<height;++i) axes.host[width+i]=areaAxis(i,h,height);
    if(!axes.write(width+height,stream)) return false;
    sw=w; sh=h; dw=width; dh=height;
  }
  for(int i=0;i<h;++i) std::copy_n(src+i*step,w,pixels.host+i*w);
  if(!pixels.write(size_t(w)*h,stream)) { wait(stream); return false; }
  resizeGray<<<dim3((width+31)/32,(height+7)/8),dim3(32,8),0,stream>>>(
      pixels.device,w,dst,width,height,axes.device);
  if(cudaGetLastError()!=cudaSuccess) { wait(stream); return false; }
  return true;
}
const Match* mutual(const float* device,int rows,int cols,int stride,float threshold,cudaStream_t stream) {
  static thread_local Storage<Match> matches;
  if(rows<=0 || cols<=0 || cols>stride || !matches.reserve(rows)) return nullptr;
  rowBest<<<rows,128,0,stream>>>(device,rows,cols,stride,threshold,matches.device);
  const bool ok=cudaGetLastError()==cudaSuccess && matches.read(rows,stream);
  return wait(stream) && ok ? matches.host : nullptr;
}

namespace {
struct Stream {
  cudaStream_t handle = nullptr;
  Stream() { cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking); }
  ~Stream() { if (handle) cudaStreamDestroy(handle); }
};
cudaStream_t mapStream() {
  static thread_local Stream stream;
  return stream.handle;
}

template<class T>
bool upload(Storage<T>& storage, const T* data, size_t n, cudaStream_t stream) {
  if (!storage.reserve(n)) return false;
  std::copy_n(data, n, storage.host);
  return storage.write(n, stream);
}

template<class T>
const T* finish(Storage<T>& out, int count, cudaStream_t stream) {
  const bool ok = cudaGetLastError() == cudaSuccess && out.read(count, stream);
  return wait(stream) && ok ? out.host : nullptr;
}

__global__ void radtan(const Point* points, int n, Calibration c, Pixel* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const Point p = points[i];
  // Ask the camera model to resolve singular, masked and rear-hemisphere cases.
  if ((p.w < 0 ? -p.z : p.z) < 1.e-12) {
    out[i] = {NAN, NAN};
    return;
  }
  const double invZ = 1. / p.z, x = p.x * invZ, y = p.y * invZ;
  const double xx = x*x, yy = y*y, xy = x*y, r = xx + yy;
  const double d = c.k[4]*r + c.k[5]*r*r;
  const double u = x + x*d + 2.*c.k[6]*xy + c.k[7]*(r + 2.*xx);
  const double v = y + y*d + 2.*c.k[7]*xy + c.k[6]*(r + 2.*yy);
  out[i] = {c.k[0]*u + c.k[2], c.k[1]*v + c.k[3]};
}

__global__ void angularError(const Observation* data, int n, Pose pose, double* scores) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const auto& obs = data[i];
  double p[3], norm = 0., error = 0.;
  for (int j = 0; j < 3; ++j) {
    const double* r = pose.row[j];
    p[j] = r[0]*obs.xyz[0] + r[1]*obs.xyz[1] + r[2]*obs.xyz[2] + r[3];
    norm += p[j]*p[j];
  }
  norm = sqrt(norm);
  for (int j = 0; j < 3; ++j) {
    const double e = p[j]/norm - obs.bearing[j];
    error += e*e;
  }
  scores[i] = error / obs.variance;
}

// A warp owns one keypoint. Preserve the landmark order and aggregate multiple
// views of one landmark before considering it for the ratio test.
__global__ void bestTwo(const Pixel* keys, const float* query, const Landmark* map,
                        int m, const float* train, double radiusSq, double limit,
                        Candidate* result) {
  const int i = blockIdx.x, lane = threadIdx.x;
  const Pixel key = keys[i];
  Candidate best{-1, limit, 1.e9, 0.};
  if (isfinite(key.u)) {
    for (int j = 0; j < m; ++j) {
      const double du = map[j].projection.u - key.u, dv = map[j].projection.v - key.v;
      const double r2 = du*du + dv*dv;
      if (r2 > radiusSq) continue;
      float cost = 1.e9f;
      for (int d = 0; d < map[j].count; ++d) {
        const float* target = train + (map[j].first + d)*256;
        float dot = 0.f;
        for (int k = lane; k < 256; k += 32) dot += query[256*i+k]*target[k];
        for (int step = 16; step; step /= 2)
          dot += __shfl_down_sync(0xffffffff, dot, step);
        cost = fminf(cost, fmaxf(0.f, 2.f - 2.f*dot));
      }
      if (lane == 0) {
        if (cost < best.best) {
          if (best.index >= 0) best.second = best.best;
          best.best = cost;
          best.index = j;
          best.reprojection = sqrt(r2);
        } else if (cost < best.second) best.second = cost;
      }
    }
  }
  if (!lane) result[i] = best;
}
}  // namespace

const Pixel* project(const Point* points, int n, Calibration c) {
  static thread_local Storage<Point> input;
  static thread_local Storage<Pixel> result;
  auto s = mapStream();
  if (!s || n <= 0 || !result.reserve(n) || !upload(input, points, n, s)) return nullptr;
  radtan<<<(n+127)/128, 128, 0, s>>>(input.device, n, c, result.device);
  return finish(result, n, s);
}

const double* score(const Observation* data, int n, Pose transform) {
  static thread_local Storage<Observation> input;
  static thread_local Storage<double> result;
  auto s = mapStream();
  if (!s || n <= 0 || !result.reserve(n) || !upload(input, data, n, s)) return nullptr;
  angularError<<<(n+127)/128, 128, 0, s>>>(input.device, n, transform, result.device);
  return finish(result, n, s);
}

const Candidate* search(const Pixel* keys, const float* features, int n,
                        const Landmark* map, int m, const float* descriptors, int rows,
                        double radiusSq, double threshold) {
  static thread_local Storage<Pixel> pixels;
  static thread_local Storage<Landmark> landmarks;
  static thread_local Storage<float> query, train;
  static thread_local Storage<Candidate> result;
  auto s = mapStream();
  if (!s || n <= 0 || m <= 0 || rows <= 0 || !result.reserve(n)) return nullptr;
  if (!upload(pixels, keys, n, s) || !upload(landmarks, map, m, s) ||
      !upload(query, features, size_t(n)*256, s) ||
      !upload(train, descriptors, size_t(rows)*256, s)) {
    wait(s);
    return nullptr;
  }
  bestTwo<<<n, 32, 0, s>>>(pixels.device, query.device, landmarks.device, m,
                            train.device, radiusSq, threshold, result.device);
  return finish(result, n, s);
}
}  // namespace okvis::vio_cuda
