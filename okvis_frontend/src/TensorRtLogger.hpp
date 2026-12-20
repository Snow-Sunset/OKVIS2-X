// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <NvInfer.h>
#include <glog/logging.h>

namespace okvis {

// TensorRT requires the same logger for all concurrent runtimes in a process.
inline nvinfer1::ILogger& tensorRtLogger() {
  class Logger final : public nvinfer1::ILogger {
   public:
    void log(Severity severity, const char* msg) noexcept override {
      if (severity <= Severity::kERROR) {
        LOG(ERROR) << "[TensorRT] " << msg;
      } else if (severity == Severity::kWARNING) {
        LOG(WARNING) << "[TensorRT] " << msg;
      }
    }
  };
  static Logger logger;
  return logger;
}

}  // namespace okvis
