cmake_minimum_required(VERSION 3.8...3.30)

find_package(Boost REQUIRED COMPONENTS filesystem)
find_package(Eigen3 REQUIRED)
find_package(Glog REQUIRED)
find_package(OpenCV REQUIRED core imgcodecs imgproc highgui calib3d)
find_package(PCL REQUIRED)

# Generate the configured header file
configure_file(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/okvisConfig.hpp.in "${CMAKE_CURRENT_BINARY_DIR}/include/okvis/okvisConfig.hpp" @ONLY)

set(LIB_NAME okvis_multisensor_processing)
add_library(${LIB_NAME}
  include/okvis/DatasetReader.hpp
  include/okvis/DatasetWriter.hpp
  include/okvis/QueuedTrajectory.hpp
  include/okvis/Realsense.hpp
  include/okvis/RealsenseRgbd.hpp
  include/okvis/RpgDatasetReader.hpp
  include/okvis/ThreadedSlam.hpp
  include/okvis/TrajectoryOutput.hpp
  include/okvis/ViSensorBase.hpp
  include/okvis/ViVisualizer.hpp
  include/okvis/implementation/QueuedTrajectory.hpp
  include/okvis/threadsafe/ThreadsafeQueue.hpp
  src/DatasetReader.cpp
  src/DatasetWriter.cpp
  src/XDatasetReader.cpp
  src/LeicaDatasetReader.cpp
  src/RpgDatasetReader.cpp
  src/SubmappingInterface.cpp
  src/ThreadedSlam.cpp
  src/ThreadedSlamTracking.cpp
  src/TrajectoryOutput.cpp
  src/ViVisualizer.cpp
)
target_include_directories(${LIB_NAME}
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>
    $<INSTALL_INTERFACE:include>
    ${GLOG_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
)
target_link_libraries(${LIB_NAME}
  ${GLOG_LIBRARIES}
  ${OpenCV_LIBS}
  Boost::filesystem
  Eigen3::Eigen
  okvis::CV
  okvis::Ceres
  okvis::Common
  okvis::Frontend
  okvis::Mapping
  okvis::Kinematics
  okvis::Time
  okvis::Timing
  okvis::Util
  ${PCL_LIBRARIES}
)
target_compile_features(${LIB_NAME} PUBLIC cxx_std_${OKVIS_CXX_STANDARD})
target_compile_options(${LIB_NAME}
  PUBLIC
    ${OKVIS_PUBLIC_CXX_FLAGS}
  PRIVATE
    ${OKVIS_PRIVATE_CXX_FLAGS}
)

if(USE_COLIDMAP)
  target_compile_definitions(${LIB_NAME} PUBLIC OKVIS_COLIDMAP)
endif()

if(USE_LIDAR_CUDA)
  add_library(okvis_lidar_submap_cuda OBJECT src/LidarSubmapCuda.cu)
  set_target_properties(okvis_lidar_submap_cuda PROPERTIES
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES POSITION_INDEPENDENT_CODE YES)
  target_compile_options(okvis_lidar_submap_cuda PRIVATE --fmad=false)
  target_link_libraries(okvis_lidar_submap_cuda PRIVATE CUDA::cudart)
  target_sources(${LIB_NAME} PRIVATE $<TARGET_OBJECTS:okvis_lidar_submap_cuda>)
  target_compile_definitions(${LIB_NAME} PRIVATE OKVIS_USE_LIDAR_CUDA)
  target_link_libraries(${LIB_NAME} CUDA::cudart)
endif()

if(HAVE_LIBREALSENSE)
  find_package(realsense2 REQUIRED)
  target_sources(${LIB_NAME}
    PRIVATE
      src/Realsense.cpp
      src/RealsenseRgbd.cpp
  )
  target_link_libraries(${LIB_NAME}
    realsense2::realsense2
  )
endif()
add_library(okvis::MultisensorProcessing ALIAS ${LIB_NAME})

install(TARGETS ${LIB_NAME} EXPORT okvisTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(DIRECTORY include/okvis DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} FILES_MATCHING PATTERN "*.hpp")
install(DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/include/okvis DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} FILES_MATCHING PATTERN "*.hpp")

if(BUILD_TESTS OR BUILD_POINT_TO_PLANE_TESTS)
  find_package(Threads REQUIRED)
  if(USE_LIDAR_CUDA)
    add_executable(okvis_lidar_submap_cuda_test test/TestLidarSubmapCuda.cpp
      $<TARGET_OBJECTS:okvis_lidar_submap_cuda>)
    target_include_directories(okvis_lidar_submap_cuda_test PRIVATE src)
    target_link_libraries(okvis_lidar_submap_cuda_test PRIVATE CUDA::cudart Eigen3::Eigen)
    add_test(NAME okvis_lidar_submap_cuda COMMAND okvis_lidar_submap_cuda_test)
    set_tests_properties(okvis_lidar_submap_cuda PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 20)
  endif()
  add_executable(okvis_feature_track_visualization_test test/TestFeatureTrackVisualization.cpp)
  target_link_libraries(okvis_feature_track_visualization_test PRIVATE okvis::MultisensorProcessing)
  add_test(NAME okvis_feature_track_visualization COMMAND okvis_feature_track_visualization_test)
  set_tests_properties(okvis_feature_track_visualization PROPERTIES TIMEOUT 20)
  add_executable(okvis_bounded_queue_test test/TestBoundedQueue.cpp)
  target_include_directories(okvis_bounded_queue_test PRIVATE include ${GLOG_INCLUDE_DIRS})
  target_link_libraries(okvis_bounded_queue_test PRIVATE ${GLOG_LIBRARIES} Threads::Threads)
  add_test(NAME okvis_bounded_queue COMMAND okvis_bounded_queue_test)
  set_tests_properties(okvis_bounded_queue PROPERTIES TIMEOUT 5)
  add_executable(okvis_lidar_measurement_buffer_test test/TestLidarMeasurementBuffer.cpp)
  target_link_libraries(okvis_lidar_measurement_buffer_test PRIVATE okvis::Common Threads::Threads)
  target_include_directories(okvis_lidar_measurement_buffer_test PRIVATE include)
  add_test(NAME okvis_lidar_measurement_buffer COMMAND okvis_lidar_measurement_buffer_test)
  add_executable(okvis_realtime_lidar_measurement_buffer_test test/TestRealtimeLidarMeasurementBuffer.cpp)
  target_link_libraries(okvis_realtime_lidar_measurement_buffer_test PRIVATE okvis::Common Threads::Threads)
  target_include_directories(okvis_realtime_lidar_measurement_buffer_test PRIVATE include)
  add_test(NAME okvis_realtime_lidar_measurement_buffer COMMAND okvis_realtime_lidar_measurement_buffer_test)
  add_executable(okvis_plane_only_mapping_test test/TestPlaneOnlyMapping.cpp)
  target_link_libraries(okvis_plane_only_mapping_test PRIVATE okvis::MultisensorProcessing)
  add_test(NAME okvis_plane_only_mapping COMMAND okvis_plane_only_mapping_test)
  set_tests_properties(okvis_plane_only_mapping PROPERTIES TIMEOUT 20)
  add_executable(okvis_bounded_submap_history_test test/TestBoundedSubmapHistory.cpp)
  target_link_libraries(okvis_bounded_submap_history_test PRIVATE okvis::MultisensorProcessing)
  add_test(NAME okvis_bounded_submap_history COMMAND okvis_bounded_submap_history_test)
  set_tests_properties(okvis_bounded_submap_history PROPERTIES TIMEOUT 20)
endif()

if(BUILD_TESTS)
  set(TEST_NAME okvis_multisensor_processing_test)
  add_executable(${TEST_NAME}
    test/test_main.cpp
  )
  target_link_libraries(${TEST_NAME}
    ${LIB_NAME}
    gmock
    gtest
  )
  target_compile_options(${TEST_NAME}
    PUBLIC
      ${OKVIS_PUBLIC_CXX_FLAGS}
    PRIVATE
      ${OKVIS_PRIVATE_CXX_FLAGS}
  )
  add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})
endif()
