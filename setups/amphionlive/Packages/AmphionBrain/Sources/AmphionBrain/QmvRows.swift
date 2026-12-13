import MLX

// Affine quantized x @ w.T for a few rows that gives, per row, bit for bit the result of MLX's one-row qmv_fast.
// Header: load_vector and qdot copied from MLX (mlx/backend/metal/kernels/quantized.h, Copyright 2023-2024 Apple Inc., MIT).
let qmvRowsHeader = #"""
#include <metal_simdgroup>
template <int bits, int wsize = 8>
inline constexpr short get_pack_factor() {
  return (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : wsize / bits);
}

template <int bits, int wsize = 8>
inline constexpr short get_bytes_per_pack() {
  constexpr int power_of_2_bits = (bits & (bits - 1)) == 0;
  return power_of_2_bits ? (wsize / 8) : (bits == 5 ? 5 : 3);
}

template <typename T, typename U, int values_per_thread, int bits>
inline U load_vector(const device T* x, thread U* x_thread) {
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  U sum = 0;

  if (bits == 1) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1];
      x_thread[i + 2] = x[i + 2];
      x_thread[i + 3] = x[i + 3];
      x_thread[i + 4] = x[i + 4];
      x_thread[i + 5] = x[i + 5];
      x_thread[i + 6] = x[i + 6];
      x_thread[i + 7] = x[i + 7];
    }
  }

  else if (bits == 2) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  }

  else if (bits == 4) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < values_per_thread; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  return sum;
}

template <typename T, typename U, int values_per_thread, int bits>
inline U load_vector_safe(const device T* x, thread U* x_thread, int N) {
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  U sum = 0;

  if (bits == 1) {
    for (int i = 0; i < N; i += 8) {
      sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3] + x[i + 4] + x[i + 5] +
          x[i + 6] + x[i + 7];
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1];
      x_thread[i + 2] = x[i + 2];
      x_thread[i + 3] = x[i + 3];
      x_thread[i + 4] = x[i + 4];
      x_thread[i + 5] = x[i + 5];
      x_thread[i + 6] = x[i + 6];
      x_thread[i + 7] = x[i + 7];
    }
  }

  else if (bits == 2) {
    for (int i = 0; i < N; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 4.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 64.0f;
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < N; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);

      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 8.0f;
      x_thread[i + 2] = x[i + 2] / 64.0f;
      x_thread[i + 3] = x[i + 3] / 2.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 128.0f;
      x_thread[i + 6] = x[i + 6] / 4.0f;
      x_thread[i + 7] = x[i + 7] / 32.0f;
    }
  }

  else if (bits == 4) {
    for (int i = 0; i < N; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 16.0f;
      x_thread[i + 2] = x[i + 2] / 256.0f;
      x_thread[i + 3] = x[i + 3] / 4096.0f;
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < N; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < N; i += 4) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 64.0f;
      x_thread[i + 2] = x[i + 2] / 16.0f;
      x_thread[i + 3] = x[i + 3] / 4.0f;
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < N; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }

  for (int i = N; i < values_per_thread; i++) {
    x_thread[i] = 0;
  }

  return sum;
}

template <typename U, int values_per_thread, int bits>
inline U qdot(
    const device uint8_t* w,
    const thread U* x_thread,
    U scale,
    U bias,
    U sum) {
  static_assert(
      bits == 1 || bits == 2 || bits == 3 || bits == 4 || bits == 5 ||
          bits == 6 || bits == 8,
      "Template undefined for bits not in {1, 2, 3, 4, 5, 6, 8}");

  U accum = 0;

  if (bits == 1) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      uint8_t wb = w[i];
      accum += select(U(0), x_thread[8 * i], bool(wb & 0x01));
      accum += select(U(0), x_thread[8 * i + 1], bool(wb & 0x02));
      accum += select(U(0), x_thread[8 * i + 2], bool(wb & 0x04));
      accum += select(U(0), x_thread[8 * i + 3], bool(wb & 0x08));
      accum += select(U(0), x_thread[8 * i + 4], bool(wb & 0x10));
      accum += select(U(0), x_thread[8 * i + 5], bool(wb & 0x20));
      accum += select(U(0), x_thread[8 * i + 6], bool(wb & 0x40));
      accum += select(U(0), x_thread[8 * i + 7], bool(wb & 0x80));
    }
  }

  else if (bits == 2) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (w[i] & 0x03) +
           x_thread[4 * i + 1] * (w[i] & 0x0c) +
           x_thread[4 * i + 2] * (w[i] & 0x30) +
           x_thread[4 * i + 3] * (w[i] & 0xc0));
    }
  }

  else if (bits == 3) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 3 * i;

      accum += (w[0] & 0x07) * x_thread[0];
      accum += (w[0] & 0x38) * x_thread[1];
      accum += (w[0] & 0xc0) * x_thread[2];
      accum += (w[1] & 0x01) * (x_thread[2] * 256.0f);

      accum += (w[1] & 0x0e) * x_thread[3];
      accum += (w[1] & 0x70) * x_thread[4];
      accum += (w[1] & 0x80) * x_thread[5];
      accum += (w[2] & 0x03) * (x_thread[5] * 256.0f);

      accum += (w[2] & 0x1c) * x_thread[6];
      accum += (w[2] & 0xe0) * x_thread[7];
    }
  }

  else if (bits == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < (values_per_thread / 4); i++) {
      accum +=
          (x_thread[4 * i] * (ws[i] & 0x000f) +
           x_thread[4 * i + 1] * (ws[i] & 0x00f0) +
           x_thread[4 * i + 2] * (ws[i] & 0x0f00) +
           x_thread[4 * i + 3] * (ws[i] & 0xf000));
    }
  }

  else if (bits == 5) {
    for (int i = 0; i < (values_per_thread / 8); i++) {
      x_thread += 8 * i;
      w += 5 * i;

      accum += (w[0] & 0x1f) * x_thread[0];
      accum += (w[0] & 0xe0) * x_thread[1];
      accum += (w[1] & 0x3) * (x_thread[1] * 256.0f);
      accum += (w[1] & 0x7c) * x_thread[2];
      accum += (w[1] & 0x80) * x_thread[3];
      accum += (w[2] & 0xf) * (x_thread[3] * 256.0f);
      accum += (w[2] & 0xf0) * x_thread[4];
      accum += (w[3] & 0x1) * (x_thread[4] * 256.0f);
      accum += (w[3] & 0x3e) * x_thread[5];
      accum += (w[3] & 0xc0) * x_thread[6];
      accum += (w[4] & 0x7) * (x_thread[6] * 256.0f);
      accum += (w[4] & 0xf8) * x_thread[7];
    }
  }

  else if (bits == 6) {
    for (int i = 0; i < (values_per_thread / 4); i++) {
      x_thread += 4 * i;
      w += 3 * i;

      accum += (w[0] & 0x3f) * x_thread[0];

      accum += (w[0] & 0xc0) * x_thread[1];
      accum += (w[1] & 0x0f) * (x_thread[1] * 256.0f);

      accum += (w[1] & 0xf0) * x_thread[2];
      accum += (w[2] & 0x03) * (x_thread[2] * 256.0f);

      accum += (w[2] & 0xfc) * x_thread[3];
    }
  }

  else if (bits == 8) {
    for (int i = 0; i < values_per_thread; i++) {
      accum += x_thread[i] * w[i];
    }
  }

  return scale * accum + sum * bias;
}
"""#

let qmvRowsSource = #"""

  constexpr int packs_per_thread = BITS <= 2 ? 1 : 2;
  constexpr int results_per_simdgroup = 4;
  constexpr int pack_factor = get_pack_factor<BITS, 32>();
  constexpr int bytes_per_pack = get_bytes_per_pack<BITS, 32>();
  constexpr int values_per_thread = pack_factor * packs_per_thread;
  constexpr int block_size = values_per_thread * 32;
  constexpr int scale_step_per_thread = GS / values_per_thread;
  typedef float U;

  const device uint8_t* ws = (const device uint8_t*)w;
  const device T* sc = scales;
  const device T* bi = biases;
  thread U x_thread[ROWS][values_per_thread];
  thread U result[ROWS][results_per_simdgroup];
  for (int m = 0; m < ROWS; m++) {
    for (int r = 0; r < results_per_simdgroup; r++) {
      result[m][r] = 0;
    }
  }

  const int in_vec_size_w = K * bytes_per_pack / pack_factor;
  const int in_vec_size_g = K / GS;
  const int out_row = threadgroup_position_in_grid.y * (2 * results_per_simdgroup) +
      simdgroup_index_in_threadgroup * results_per_simdgroup;
  const uint simd_lid = thread_index_in_simdgroup;

  ws += out_row * in_vec_size_w + simd_lid * packs_per_thread * bytes_per_pack;
  sc += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  bi += out_row * in_vec_size_g + simd_lid / scale_step_per_thread;
  const device T* xp = x + simd_lid * values_per_thread;

  for (int k = 0; k < K; k += block_size) {
    if (ROW_OUTER) {
      for (int m = 0; m < ROWS; m++) {
        U sum = load_vector<T, U, values_per_thread, BITS>(xp + m * K, x_thread[0]);
        for (int row = 0; row < results_per_simdgroup; row++) {
          auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
          U s = sc[row * in_vec_size_g];
          U b = bi[row * in_vec_size_g];
          result[m][row] += qdot<U, values_per_thread, BITS>(wl, x_thread[0], s, b, sum);
        }
      }
    } else {
      U sum[ROWS];
      for (int m = 0; m < ROWS; m++) {
        sum[m] = load_vector<T, U, values_per_thread, BITS>(xp + m * K, x_thread[m]);
      }
      for (int row = 0; row < results_per_simdgroup; row++) {
        auto wl = (const device uint8_t*)(ws + row * in_vec_size_w);
        U s = sc[row * in_vec_size_g];
        U b = bi[row * in_vec_size_g];
        for (int m = 0; m < ROWS; m++) {
          result[m][row] += qdot<U, values_per_thread, BITS>(wl, x_thread[m], s, b, sum[m]);
        }
      }
    }
    ws += block_size * bytes_per_pack / pack_factor;
    sc += block_size / GS;
    bi += block_size / GS;
    xp += block_size;
  }

  for (int m = 0; m < ROWS; m++) {
    for (int row = 0; row < results_per_simdgroup; row++) {
      U r = simd_sum(result[m][row]);
      if (simd_lid == 0) {
        y[m * N + out_row + row] = static_cast<T>(r);
      }
    }
  }

"""#

let qmvRowsKernel = MLXFast.metalKernel(
    name: "amphion_qmv_rows", inputNames: ["x", "w", "scales", "biases"], outputNames: ["y"],
    source: qmvRowsSource, header: qmvRowsHeader)

/// nil: per-bits default; set to compare the two loop orders (same values).
nonisolated(unsafe) var qmvRowsRowOuter: Bool? = nil

/// K alignment of MLX's qmv_fast (the kernel these rows reproduce).
func qmvFastAlignment(_ bits: Int) -> Int {
    let packFactor = (bits == 3 || bits == 5) ? 8 : (bits == 6 ? 4 : 32 / bits)
    return packFactor * (bits == 2 ? 1 : 2) * 32
}

func qmvRowsSupported(rows: Int, k: Int, n: Int, bits: Int, groupSize: Int) -> Bool {
    rows >= 2 && rows <= 8 && [2, 3, 4, 5, 6, 8].contains(bits) && groupSize == 64
        && n % 8 == 0 && k % qmvFastAlignment(bits) == 0
}

/// x [..., K] with 2...8 rows; same values as quantizedMatmul one row at a time.
func qmvRows(_ x: MLXArray, _ w: MLXArray, scales: MLXArray, biases: MLXArray, groupSize: Int, bits: Int) -> MLXArray {
    let k = x.dim(-1)
    let rows = x.size / k
    let n = scales.dim(0)
    precondition(qmvRowsSupported(rows: rows, k: k, n: n, bits: bits, groupSize: groupSize), "qmvRows shape")
    let out = qmvRowsKernel(
        [x.reshaped(rows, k), w, scales, biases],
        template: [("T", x.dtype), ("ROWS", rows), ("BITS", bits), ("GS", groupSize), ("K", k), ("N", n),
                   ("ROW_OUTER", qmvRowsRowOuter ?? (bits == 4))],
        grid: (32, 2 * (n / 8), 1), threadGroup: (32, 2, 1),
        outputShapes: [[rows, n]], outputDTypes: [x.dtype])
    return out[0].reshaped(Array(x.shape.dropLast()) + [n])
}

public func setQmvRowsRowOuter(_ v: Bool?) { qmvRowsRowOuter = v }

public func qmvRowsForTest(_ x: MLXArray, _ w: MLXArray, scales: MLXArray, biases: MLXArray, groupSize: Int, bits: Int) -> MLXArray {
    qmvRows(x, w, scales: scales, biases: biases, groupSize: groupSize, bits: bits)
}
