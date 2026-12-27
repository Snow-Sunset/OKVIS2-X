cmake_minimum_required(VERSION 3.8...3.30)

find_package(Eigen3 REQUIRED)
find_package(Glog REQUIRED)
find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui features2d calib3d video)
if(USE_SYSTEM_BRISK)
  find_package(brisk REQUIRED)
endif()
if(USE_SYSTEM_DBOW2)
  find_package(DBoW2 REQUIRED)
endif()
if(USE_SYSTEM_CERES)
  find_package(Ceres REQUIRED)
endif()
if(USE_NN AND NOT Torch_FOUND)
  find_package(Torch REQUIRED)
endif()
if(USE_HFNET OR USE_MOGE_TRT)
  find_package(CUDAToolkit REQUIRED)
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS ${TensorRT_ROOT} $ENV{TensorRT_ROOT} /usr/include/x86_64-linux-gnu /usr/local/TensorRT/include /opt/TensorRT/include
    PATH_SUFFIXES include)
  find_library(TENSORRT_LIBRARY nvinfer
    HINTS ${TensorRT_ROOT} $ENV{TensorRT_ROOT} /usr/lib/x86_64-linux-gnu /usr/local/TensorRT/lib /opt/TensorRT/lib
    PATH_SUFFIXES lib lib64)
  if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_LIBRARY)
    message(FATAL_ERROR "TensorRT required (NvInfer.h and libnvinfer). Set -DTensorRT_ROOT=/path/to/TensorRT or install libnvinfer-dev.")
  endif()
  message(STATUS "TensorRT enabled: include=${TENSORRT_INCLUDE_DIR}, lib=${TENSORRT_LIBRARY}")
endif()

set(LIB_NAME okvis_frontend)
add_library(${LIB_NAME}
  include/DBoW2/FBrisk.hpp
  include/okvis/DescriptorMatching.hpp
  include/okvis/HfNetExtractor.hpp
  include/okvis/ViInitializer.hpp
  include/okvis/triangulation/stereo_triangulation.hpp
  include/opengv/absolute_pose/FrameNoncentralAbsoluteAdapter.hpp
  include/opengv/absolute_pose/LoopclosureNoncentralAbsoluteAdapter.hpp
  include/opengv/relative_pose/FrameRelativeAdapter.hpp
  include/opengv/sac_problems/absolute_pose/FrameAbsolutePoseSacProblem.hpp
  include/opengv/sac_problems/relative_pose/FrameRelativePoseSacProblem.hpp
  include/opengv/sac_problems/relative_pose/FrameRotationOnlySacProblem.hpp
  src/FBrisk.cpp
  src/FrameNoncentralAbsoluteAdapter.cpp
  src/FrameRelativeAdapter.cpp
  src/Frontend.cpp
  src/FrontendPlaceRecognition.cpp
  src/HfNetExtractor.cpp
  src/TrackingFrontend.cpp
  src/MonocularTriangulation.cpp
  src/MonocularDepth.cpp
  src/MogeInference.cpp
  src/TemporalFeatureTracker.cpp
  src/TemporalMatching.cpp
  src/ViInitializer.cpp
  src/LoopclosureNoncentralAbsoluteAdapter.cpp
  src/stereo_triangulation.cpp
)
target_include_directories(${LIB_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
  PRIVATE
    ${DBoW2_INCLUDE_DIRS}
    ${GLOG_INCLUDE_DIRS}
    ${OPENGV_INCLUDE_DIRS}
    ${TORCH_INCLUDE_DIRS}
)
target_link_libraries(${LIB_NAME}
  PUBLIC
    Eigen3::Eigen
    okvis::Ceres
    okvis::CV
    okvis::Kinematics
    okvis::Timing
    okvis::Util
    brisk::brisk
    ${DBoW2_LIBRARIES}
  PRIVATE
    ${GLOG_LIBRARIES}
    Threads::Threads
    ${OPENGV_LIBRARIES}
    ${OpenCV_LIBS}
    ${TORCH_LIBRARIES}
    Ceres::ceres
)
target_compile_features(${LIB_NAME} PUBLIC cxx_std_${OKVIS_CXX_STANDARD})
target_compile_options(${LIB_NAME}
  PUBLIC
    ${OKVIS_PUBLIC_CXX_FLAGS}
  PRIVATE
    ${OKVIS_PRIVATE_CXX_FLAGS}
)
if(USE_MOGE_TRT)
  target_sources(${LIB_NAME} PRIVATE src/MogeTensorRT.cpp)
  target_compile_definitions(${LIB_NAME} PRIVATE OKVIS_USE_MOGE_TRT)
  target_include_directories(${LIB_NAME} SYSTEM PRIVATE ${TENSORRT_INCLUDE_DIR})
  target_link_libraries(${LIB_NAME} PRIVATE ${TENSORRT_LIBRARY} CUDA::cudart)
endif()
if(USE_MOGE)
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS ${ONNXRUNTIME_ROOT} ENV ONNXRUNTIME_ROOT PATH_SUFFIXES include include/onnxruntime/core/session)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime
    HINTS ${ONNXRUNTIME_ROOT} ENV ONNXRUNTIME_ROOT PATH_SUFFIXES lib lib64)
  if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIBRARY)
    message(FATAL_ERROR "USE_MOGE=ON requires the ONNX Runtime C++ SDK. Set ONNXRUNTIME_ROOT.")
  endif()
  target_compile_definitions(${LIB_NAME} PRIVATE OKVIS_USE_MOGE)
  target_include_directories(${LIB_NAME} SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(${LIB_NAME} PRIVATE ${ONNXRUNTIME_LIBRARY})
endif()
if(USE_NN)
  target_compile_definitions(${LIB_NAME} PUBLIC OKVIS_USE_NN C10_USE_GLOG)
  target_compile_options(${LIB_NAME} PUBLIC ${TORCH_CXX_FLAGS})
  if(USE_GPU)
    target_compile_definitions(${LIB_NAME} PUBLIC OKVIS_USE_GPU)
  endif()
endif()
if(USE_HFNET)
  add_library(okvis_hfnet_cuda OBJECT src/VioCuda.cu src/HfNetCuda.cu src/HfNetCuda.hpp)
  set_target_properties(okvis_hfnet_cuda PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES POSITION_INDEPENDENT_CODE YES)
  target_compile_options(okvis_hfnet_cuda PRIVATE --fmad=false)
  target_link_libraries(okvis_hfnet_cuda PRIVATE CUDA::cudart)
  target_sources(${LIB_NAME} PRIVATE $<TARGET_OBJECTS:okvis_hfnet_cuda>)
  target_compile_definitions(${LIB_NAME} PUBLIC OKVIS_USE_HFNET)
  target_include_directories(${LIB_NAME} PRIVATE ${TENSORRT_INCLUDE_DIR})
  target_link_libraries(${LIB_NAME} PRIVATE ${TENSORRT_LIBRARY} CUDA::cudart)
endif()
add_library(okvis::Frontend ALIAS ${LIB_NAME})

# the DBoW2 pre-built vocabulary
add_custom_command(TARGET ${LIB_NAME} POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy
          ${CMAKE_CURRENT_SOURCE_DIR}/../resources/small_voc.yml.gz
          ${CMAKE_CURRENT_BINARY_DIR}/..)

# and the network
add_custom_command(TARGET ${LIB_NAME} POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy
          ${CMAKE_CURRENT_SOURCE_DIR}/../resources/fast-scnn.pt
          ${CMAKE_CURRENT_BINARY_DIR}/..)

install(TARGETS ${LIB_NAME} EXPORT okvisTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/okvis DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} FILES_MATCHING PATTERN "*.hpp")

if(BUILD_TESTS OR BUILD_POINT_TO_PLANE_TESTS)
  add_executable(okvis_temporal_frontend_test test/TestTemporalFrontend.cpp)
  target_link_libraries(okvis_temporal_frontend_test PRIVATE okvis::Frontend ${OpenCV_LIBS})
  add_test(NAME okvis_temporal_frontend COMMAND okvis_temporal_frontend_test
    "${CMAKE_CURRENT_SOURCE_DIR}/../resources")
  set_tests_properties(okvis_temporal_frontend PROPERTIES TIMEOUT 60)
  add_executable(okvis_tracking_frontend_test test/TestTrackingFrontend.cpp)
  target_link_libraries(okvis_tracking_frontend_test PRIVATE okvis::Frontend Threads::Threads)
  add_test(NAME okvis_tracking_frontend COMMAND okvis_tracking_frontend_test)
  set_tests_properties(okvis_tracking_frontend PROPERTIES TIMEOUT 30)
  add_executable(okvis_vi_initializer_test test/TestViInitializer.cpp)
  target_link_libraries(okvis_vi_initializer_test PRIVATE okvis::Frontend Threads::Threads)
  add_test(NAME okvis_vi_initializer COMMAND okvis_vi_initializer_test)
  set_tests_properties(okvis_vi_initializer PROPERTIES TIMEOUT 30)
  add_executable(okvis_async_place_recognition_test test/TestAsyncPlaceRecognition.cpp)
  target_link_libraries(okvis_async_place_recognition_test PRIVATE okvis::Frontend Threads::Threads)
  target_include_directories(okvis_async_place_recognition_test PRIVATE ${DBoW2_INCLUDE_DIRS})
  add_test(NAME okvis_async_place_recognition COMMAND okvis_async_place_recognition_test
    "${CMAKE_CURRENT_SOURCE_DIR}/../resources")
  set_tests_properties(okvis_async_place_recognition PROPERTIES TIMEOUT 30)
endif()

if(BUILD_TESTS AND USE_HFNET)
  add_executable(okvis_vio_cuda_test test/TestVioCuda.cpp)
  target_link_libraries(okvis_vio_cuda_test PRIVATE okvis::Frontend CUDA::cudart ${OpenCV_LIBS})
  add_test(NAME okvis_vio_cuda COMMAND okvis_vio_cuda_test)
  set_tests_properties(okvis_vio_cuda PROPERTIES SKIP_RETURN_CODE 77)
endif()
