# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# lint_cmake: -linelength
add_library(cadence_kernels kernels.cpp)

# Custom xa_nn extension kernels target hifi1/4/5 and do not compile for hifiiq.
if(NOT CORE_HIFIIQ)
  target_sources(
    cadence_kernels
    PRIVATE
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_elm_atan2_f32.c
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_elm_clamp_f32_broadcast.c
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_elm_div_mode_f32_broadcast.c
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_elm_fmod_broadcast_f32.c
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_elm_logicalxor_bool_bool.c
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_elm_pow_f32.c
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_elm_remainder_broadcast_f32.c
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_im2row.c
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_reduce_32_32.c
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/xa_nn_layer_norm_f32.c
  )
endif()

# Let files say "include <executorch/path/to/header.h>".
set(_common_include_directories
    ${EXECUTORCH_ROOT}/.. ${EXECUTORCH_ROOT}/runtime/core/portable_type/c10
)

if(CORE_HIFI5)
  set(NNLIB_DIR_NAME "nnlib-hifi5")
  set(NNLIB_ARCH_DIR "hifi5")
elseif(CORE_HIFIIQ)
  set(NNLIB_DIR_NAME "nnlib-hifi_iq")
  set(NNLIB_ARCH_DIR "hifi_iq")
else()
  set(NNLIB_DIR_NAME "nnlib-hifi4")
  set(NNLIB_ARCH_DIR "hifi4")
endif()

target_include_directories(
  cadence_kernels
  PUBLIC
    .
    ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/${NNLIB_DIR_NAME}/xa_nnlib/algo/common/include/
    ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/${NNLIB_DIR_NAME}/xa_nnlib/include/nnlib
    ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/${NNLIB_DIR_NAME}/xa_nnlib/include
    ${_common_include_directories}
)

if(NOT CORE_HIFIIQ)
  target_include_directories(
    cadence_kernels
    PUBLIC
      ${EXECUTORCH_ROOT}/backends/cadence/hifi/third-party/nnlib/${NNLIB_DIR_NAME}/xa_nnlib/algo/ndsp/${NNLIB_ARCH_DIR}/include/
  )
endif()

target_link_libraries(cadence_kernels PRIVATE xa_nnlib)
