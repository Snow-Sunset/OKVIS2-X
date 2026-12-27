// SPDX-License-Identifier: BSD-3-Clause
#include "../src/VioCuda.hpp"
#include <okvis/HfNetExtractor.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
  using namespace okvis::vio_cuda;
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
  cudaStream_t stream;
  float* data = nullptr;
  if (cudaStreamCreate(&stream) != cudaSuccess ||
      cudaMalloc(reinterpret_cast<void**>(&data), 960 * 800 * sizeof(float)) != cudaSuccess) return 1;
  cv::Mat gray(700, 1388, CV_8UC1), resized, gpu(800, 960, CV_32F);
  cv::randu(gray, 0, 256);
  cv::resize(gray, resized, gpu.size(), 0, 0, cv::INTER_AREA);
  resized.convertTo(resized, CV_32F);
  if (!prepare(gray.data, gray.step, gray.cols, gray.rows, data, gpu.cols, gpu.rows, stream)
      || !wait(stream) || cudaMemcpy(gpu.data, data, gpu.total() * sizeof(float),
                                    cudaMemcpyDeviceToHost) != cudaSuccess) return 2;
  const auto mismatch = cv::countNonZero(resized != gpu);
  std::cout << "VBR resized pixel mismatches: " << mismatch << "\n";
  // Padded, rectangular scores with ties, NaN, invalid and threshold values.
  const float scores[] = {0.6f,0.6f,0.2f,1.f, 0.6f,0.5f,NAN,1.f,
                          1.1f,0.2f,0.1f,1.f, 0.f,0.2f,0.9f,1.f};
  if (cudaMemcpy(data, scores, sizeof(scores), cudaMemcpyHostToDevice) != cudaSuccess)
    return 3;
  const auto* m = mutual(data, 4, 3, 4, .2f, stream);
  if (!m || m[0].index != 0 || m[1].index != -1 || m[2].index != -1 ||
      m[3].index != 2 || m[3].cost != 1.f - .9f) return 4;
  const Point points[] = {{1., 2., 4., 1.}, {-1., -2., -4., -1.}, {0., 0., -1., 1.}};
  const auto* pix = project(points, 3, {{4., 8., 5., 3., .1, -.2, .01, -.01}});
  if (!pix || !std::isnan(pix[2].u) || pix[0].u != pix[1].u || pix[0].v != pix[1].v)
    return 6;
  const double r = .3125, d = .1*r - .2*r*r;
  if (std::abs(pix[0].u - (5. + 4.*(.25 + .25*d + .0025 - .01*(r+.125)))) > 1.e-12 ||
      std::abs(pix[0].v - (3. + 8.*(.5 + .5*d - .0025 + .01*(r+.5)))) > 1.e-12) return 7;
  const Observation bearings[] = {{{1., 0., 1.}, {0., 0., 1.}, .5},
                                  {{1., 2., 0.}, {1., 0., 0.}, .5}};
  const auto* scores3d = score(bearings, 2, {{{1.,0.,0.,-1.},{0.,1.,0.,0.},{0.,0.,1.,0.}}});
  if (!scores3d || scores3d[0] != 0. || scores3d[1] != 4.) return 8;
  const Pixel keys[] = {{1., 1.}, {NAN, 1.}};
  const Landmark map[] = {{{2.,1.}, 0,2}, {{1.,1.},2,1}, {{9.,9.},3,1}};
  std::vector<float> train(4*256), query(2*256);
  train[0] = .5f;
  train[256] = train[512] = .875f;
  train[768] = query[0] = 1.f;
  const auto* found = search(keys, query.data(), 2, map, 3, train.data(), 4, 1., 2.);
  if (!found || found[0].index != 0 || found[0].best != .25 || found[0].second != .25 ||
      found[0].reprojection != 1. || found[1].index >= 0) return 9;
  cudaFree(data);
  cudaStreamDestroy(stream);
  if (argc >= 3) {
    okvis::HfNetConfig config;
    config.superPoint = true;
    config.localEnginePath = argv[1];
    config.keypointThreshold = .0005f;
    config.inputWidth = 960;
    config.inputHeight = 800;
    config.cudaPostprocessing = false;
    okvis::HfNetExtractor host(config);
    config.cudaPostprocessing = true;
    okvis::HfNetExtractor device(config);
    setenv("OKVIS_CUDA_SP_HOST_NORM", "1", 1);
    for (int i = 2; i < argc; ++i) {
      cv::Mat frame = cv::imread(argv[i], cv::IMREAD_GRAYSCALE), ref, compact;
      std::vector<cv::KeyPoint> cpuKeys, gpuKeys;
      unsetenv("OKVIS_CUDA_PREPROCESS");
      if (!host.extractLocal(frame,512,14.f,cpuKeys,ref)) return 10;
      setenv("OKVIS_CUDA_PREPROCESS", "1", 1);
      if (!device.extractLocal(frame,512,14.f,gpuKeys,compact) || cpuKeys.empty() ||
          cpuKeys.size() != gpuKeys.size()) return 11;
      for (size_t k = 0; k < cpuKeys.size(); ++k) {
        if (cpuKeys[k].pt != gpuKeys[k].pt || cpuKeys[k].response != gpuKeys[k].response) return 12;
      }
      const int errors = cv::countNonZero(compact != ref);
      std::cout << argv[i] << " descriptor differences " << errors << '\n';
      if (errors) return 13;
    }
  }
  return mismatch ? 5 : 0;
}
