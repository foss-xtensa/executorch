/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * All rights reserved.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once
#include <executorch/runtime/kernel/kernel_includes.h>
#include <stddef.h>
#include <xa_type_def.h>
/* For NNLIB APIs */
#include "xa_nnlib_kernels_api.h"

#if CORE_HIFIIQ
// In nnlib-hifi_iq, xa_nn_conv2d_depthwise_getsize takes 15 arguments (adds
// kernel_precision). Provide a 14-argument C++ overload to match hifi4/5
// callers.
inline WORD32 xa_nn_conv2d_depthwise_getsize(
    WORD32 input_height,
    WORD32 input_width,
    WORD32 input_channels,
    WORD32 kernel_height,
    WORD32 kernel_width,
    WORD32 channels_multiplier,
    WORD32 x_stride,
    WORD32 y_stride,
    WORD32 x_padding,
    WORD32 y_padding,
    WORD32 output_height,
    WORD32 output_width,
    WORD32 circ_buf_precision,
    WORD32 inp_data_format) {
  return xa_nn_conv2d_depthwise_getsize(
      input_height,
      input_width,
      input_channels,
      kernel_height,
      kernel_width,
      channels_multiplier,
      x_stride,
      y_stride,
      x_padding,
      y_padding,
      output_height,
      output_width,
      0, // kernel_precision (unused in nnlib-hifi_iq)
      circ_buf_precision,
      inp_data_format);
}

// In nnlib-hifi_iq, v1 matmul/fully_connected were deprecated into stubs (-1).
// Forward to v2 which handles all alignments and clamps at [-128, 127].
inline WORD32 xa_nn_matmul_asym8sxasym8s_asym8s(
    WORD8* __restrict__ p_out,
    const WORD8* __restrict__ p_mat1,
    const WORD8* __restrict__ p_mat2,
    const WORD32* __restrict__ p_bias,
    WORD32 rows,
    WORD32 cols,
    WORD32 row_stride,
    WORD32 vec_count,
    WORD32 vec_offset,
    WORD32 out_offset,
    WORD32 out_stride,
    WORD32 mat1_zero_bias,
    WORD32 vec1_zero_bias,
    WORD32 out_multiplier,
    WORD32 out_shift,
    WORD32 out_zero_bias) {
  return xa_nn_matmul_v2_asym8sxasym8s_asym8s(
      p_out,
      p_mat1,
      p_mat2,
      p_bias,
      rows,
      cols,
      row_stride,
      vec_count,
      vec_offset,
      out_offset,
      out_stride,
      mat1_zero_bias,
      vec1_zero_bias,
      out_multiplier,
      out_shift,
      out_zero_bias,
      -128,
      127,
      NULL);
}

inline WORD32 xa_nn_fully_connected_asym8sxasym8s_asym8s(
    WORD8* __restrict__ p_out,
    const WORD8* __restrict__ p_weight,
    const WORD8* __restrict__ p_inp,
    const WORD32* __restrict__ p_bias,
    WORD32 weight_depth,
    WORD32 out_depth,
    WORD32 input_zero_bias,
    WORD32 weight_zero_bias,
    WORD32 out_multiplier,
    WORD32 out_shift,
    WORD32 out_zero_bias) {
  return xa_nn_fully_connected_v2_asym8sxasym8s_asym8s(
      p_out,
      p_weight,
      p_inp,
      p_bias,
      weight_depth,
      out_depth,
      input_zero_bias,
      weight_zero_bias,
      out_multiplier,
      out_shift,
      out_zero_bias,
      -128,
      127,
      NULL);
}
#endif

using executorch::runtime::KernelRuntimeContext;
using executorch::runtime::Result;

/* Potential NNLIB function/APIs */

extern "C" void
xa_nn_elm_atan2_f32(FLOAT32* z, const FLOAT32* y, const FLOAT32* x, WORD32 N);

extern "C" WORD32 xa_nn_elm_clamp_broadcast_4D_f32Xf32xf32_f32(
    FLOAT32* __restrict__ p_out,
    const WORD32* const p_out_shape,
    const FLOAT32* __restrict__ p_inp,
    const WORD32* const p_inp_shape,
    const FLOAT32* __restrict__ p_min,
    const WORD32* const p_min_shape,
    const FLOAT32* __restrict__ p_max,
    const WORD32* const p_max_shape);

extern "C" WORD32 xa_nn_elm_div_mode_f32xf32_f32(
    FLOAT32* __restrict__ p_out,
    const FLOAT32* __restrict__ p_inp1,
    const FLOAT32* __restrict__ p_inp2,
    WORD32 num_elm,
    WORD32 mode);

extern "C" WORD32 xa_nn_elm_div_mode_broadcast_4D_f32xf32_f32(
    FLOAT32* __restrict__ p_out,
    const WORD32* const p_out_shape,
    const FLOAT32* __restrict__ p_inp1,
    const WORD32* const p_inp1_shape,
    const FLOAT32* __restrict__ p_inp2,
    const WORD32* const p_inp2_shape,
    WORD32 mode);

extern "C" WORD32 xa_nn_elm_fmod_f32xf32_f32(
    FLOAT32* __restrict__ p_out,
    const FLOAT32* __restrict__ p_inp1,
    const FLOAT32* __restrict__ p_inp2,
    WORD32 num_elm);

extern "C" WORD32 xa_nn_elm_fmod_broadcast_4D_f32xf32_f32(
    FLOAT32* __restrict__ p_out,
    const WORD32* const p_out_shape,
    const FLOAT32* __restrict__ p_inp1,
    const WORD32* const p_inp1_shape,
    const FLOAT32* __restrict__ p_inp2,
    const WORD32* const p_inp2_shape);

extern "C" WORD32 xa_nn_elm_logicalxor_boolxbool_bool(
    WORD8* __restrict__ p_out,
    const WORD8* __restrict__ p_inp1,
    const WORD8* __restrict__ p_inp2,
    WORD32 num_elm);

extern "C" void xa_nn_elm_pow_f32(
    FLOAT32* __restrict__ z,
    const FLOAT32* __restrict__ x,
    const FLOAT32* __restrict__ y,
    WORD32 N);

extern "C" WORD32 xa_nn_elm_remainder_f32xf32_f32(
    FLOAT32* __restrict__ p_out,
    const FLOAT32* __restrict__ p_inp1,
    const FLOAT32* __restrict__ p_inp2,
    WORD32 num_elm);

extern "C" WORD32 xa_nn_elm_remainder_broadcast_4D_f32xf32_f32(
    FLOAT32* __restrict__ p_out,
    const WORD32* const p_out_shape,
    const FLOAT32* __restrict__ p_inp1,
    const WORD32* const p_inp1_shape,
    const FLOAT32* __restrict__ p_inp2,
    const WORD32* const p_inp2_shape);

extern "C" WORD32 xa_nn_im2row_quantized(
    const WORD8* __restrict__ data_im,
    const WORD32 in_zero_point,
    /* input parameters*/
    const WORD32 channels,
    const WORD32 height,
    const WORD32 width,
    /* output parameters */
    const WORD32 out_height,
    const WORD32 out_width,
    /* convolution parameters */
    const WORD32 kernel_h,
    const WORD32 kernel_w,
    const WORD32 pad_h,
    const WORD32 pad_w,
    const WORD32 stride_h,
    const WORD32 stride_w,
    const WORD32 dilation_h,
    const WORD32 dilation_w,
    WORD8* __restrict__ data_col,
    WORD32 channels_last);

extern "C" WORD32 xa_nn_reduce_mean_4D_f32_f32(
    FLOAT32* __restrict__ p_out,
    const WORD32* const p_out_shape,
    const FLOAT32* __restrict__ p_inp,
    const WORD32* const p_inp_shape,
    const WORD32* __restrict__ p_axis,
    WORD32 num_out_dims,
    WORD32 num_inp_dims,
    WORD32 num_axis_dims,
    void* __restrict__ p_scratch_in);

extern "C" WORD32 xa_nn_layer_norm_f32(
    FLOAT32* __restrict__ p_out,
    FLOAT32* __restrict__ p_mean,
    FLOAT32* __restrict__ p_rstd,
    const FLOAT32* __restrict__ p_inp,
    const FLOAT32* __restrict__ p_weight,
    const FLOAT32* __restrict__ p_bias,
    WORD32 M,
    WORD32 N,
    FLOAT32 eps);

namespace impl {
namespace HiFi {
namespace kernels {

void* allocate_temp_memory(KernelRuntimeContext& ctx, size_t size);

template <typename T>
T quantize(const float x, float scale, int32_t zero_point);

template <typename T>
float dequantize(const T x, float scale, int32_t zero_point);

template <typename T>
void quantize(
    T* __restrict__ y,
    const float* __restrict__ x,
    float scale,
    int32_t zero_point,
    size_t size);

// Deuantize an int8_t/uint8_t/int16_t array to an fp32 array
template <typename T>
void dequantize(
    float* __restrict__ y,
    const T* __restrict__ x,
    float scale,
    int32_t zero_point,
    size_t size);

} // namespace kernels
} // namespace HiFi
} // namespace impl
