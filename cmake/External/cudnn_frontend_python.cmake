# Builds the native extension of torch._vendor.cudnn_frontend, the cuDNN
# frontend's Python SDPA provider vendored into torch (see
# tools/vendoring/cudnn_frontend/vendor.sh). The Python half is a checked-in
# subset of third_party/cudnn_frontend/python/cudnn; this builds the C++ half
# (_compiled_module) from the same submodule commit, in its own nanobind domain
# so that it can share a process with a pip-installed nvidia-cudnn-frontend.
#
# The extension is a separate CMake project: the frontend builds it with its
# own flags (RTTI, nanobind), which torch's build must not inherit or impose.
if(NOT __CUDNN_FRONTEND_PYTHON_INCLUDED)
  set(__CUDNN_FRONTEND_PYTHON_INCLUDED TRUE)

  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE _cudnn_frontend_nanobind_dir
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _cudnn_frontend_nanobind_result)
  if(NOT _cudnn_frontend_nanobind_result EQUAL 0)
    message(FATAL_ERROR
      "USE_CUDNN_FRONTEND_PYTHON needs the nanobind Python package at build "
      "time (pip install nanobind), or build with USE_CUDNN_FRONTEND_PYTHON=0.")
  endif()

  # A free-threaded torch (the "t" wheels) needs a free-threaded extension: a
  # module that does not declare it re-enables the GIL for the whole process.
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c
      "import sysconfig; print(int(bool(sysconfig.get_config_var('Py_GIL_DISABLED'))))"
    OUTPUT_VARIABLE _cudnn_frontend_gil_disabled
    OUTPUT_STRIP_TRAILING_WHITESPACE)
  if(_cudnn_frontend_gil_disabled STREQUAL "1")
    set(_cudnn_frontend_free_threaded ON)
  else()
    set(_cudnn_frontend_free_threaded OFF)
  endif()

  # The extension loads libcudnn at run time (the one torch already loaded);
  # it needs the headers, and the frontend's cuDNN lookup also wants the
  # library directory.
  get_filename_component(_cudnn_frontend_cudnn_lib_dir "${CUDNN_LIBRARY_PATH}" DIRECTORY)
  get_filename_component(_cudnn_frontend_cuda_root "${CUDAToolkit_BIN_DIR}" DIRECTORY)

  set(CUDNN_FRONTEND_PYTHON_BINARY_DIR "${CMAKE_BINARY_DIR}/cudnn_frontend_python")
  include(ExternalProject)
  if(POLICY CMP0225)
    # Nothing is installed from the external project; keep the newer default.
    cmake_policy(SET CMP0225 NEW)
  endif()
  ExternalProject_Add(cudnn_frontend_python
    SOURCE_DIR "${PROJECT_SOURCE_DIR}/third_party/cudnn_frontend"
    BINARY_DIR "${CUDNN_FRONTEND_PYTHON_BINARY_DIR}"
    CMAKE_ARGS
      -DCMAKE_BUILD_TYPE=Release
      -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
      -DPython_EXECUTABLE=${Python_EXECUTABLE}
      -DCUDAToolkit_ROOT=${_cudnn_frontend_cuda_root}
      -DCUDNN_INCLUDE_PATH=${CUDNN_INCLUDE_PATH}
      -DCUDNN_LIBRARY_PATH=${_cudnn_frontend_cudnn_lib_dir}
      -DCUDNN_FRONTEND_BUILD_SAMPLES=OFF
      -DCUDNN_FRONTEND_BUILD_TESTS=OFF
      -DCUDNN_FRONTEND_BUILD_PYTHON_BINDINGS=ON
      -DCUDNN_FRONTEND_PYTHON_NB_DOMAIN=torch_vendor_cudnn
      -DCUDNN_FRONTEND_PYTHON_FREE_THREADED=${_cudnn_frontend_free_threaded}
      -DCUDNN_FRONTEND_FETCH_PYBINDS_IN_CMAKE=OFF
      -Dnanobind_DIR=${_cudnn_frontend_nanobind_dir}
    BUILD_COMMAND ${CMAKE_COMMAND} --build . --target _compiled_module
    # Rebuild when the submodule changes; a no-op build is cheap.
    BUILD_ALWAYS ON
    INSTALL_COMMAND ""
    USES_TERMINAL_BUILD ON)

  # The frontend writes the extension to <binary dir>/cudnn/.
  if(SKBUILD)
    install(
      DIRECTORY "${CUDNN_FRONTEND_PYTHON_BINARY_DIR}/cudnn/"
      DESTINATION "${SKBUILD_PLATLIB_DIR}/torch/_vendor/cudnn_frontend"
      FILES_MATCHING PATTERN "_compiled_module*")
  endif()
endif()
