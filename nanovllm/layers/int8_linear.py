import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_rows(X, Q, SCALES, COLUMNS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    columns = tl.arange(0, TILE)
    values = tl.load(X + row * COLUMNS + columns, columns < COLUMNS, other=0).to(tl.float32)
    scale = tl.maximum(tl.div_rn(tl.max(tl.abs(values), axis=0), 127.0), 1e-12)
    quantized = tl.minimum(tl.maximum(tl.floor(tl.div_rn(values, scale) + 0.5), -127), 127)
    tl.store(Q + row * COLUMNS + columns, quantized.to(tl.int8), columns < COLUMNS)
    tl.store(SCALES + row, scale)


@triton.jit
def _int8_gemm(
    ACTIVATIONS, WEIGHTS, ROW_SCALES, WEIGHT_SCALES, OUTPUT,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    step = tl.arange(0, BLOCK_K)
    accumulator = tl.full((BLOCK_M, BLOCK_N), 0, tl.int32)
    for k in range(tl.cdiv(K, BLOCK_K)):
        channels = k * BLOCK_K + step
        a = tl.load(ACTIVATIONS + rows[:, None] * K + channels[None, :],
                    (rows[:, None] < M) & (channels[None, :] < K), other=0)
        b = tl.load(WEIGHTS + channels[:, None] + cols[None, :] * K,
                    (channels[:, None] < K) & (cols[None, :] < N), other=0)
        accumulator = tl.dot(a, b, accumulator, out_dtype=tl.int32)
    row_scale = tl.load(ROW_SCALES + rows, rows < M, other=0)
    col_scale = tl.load(WEIGHT_SCALES + cols, cols < N, other=0)
    scaled = accumulator.to(tl.float32) * row_scale[:, None] * col_scale[None, :]
    tl.store(OUTPUT + rows[:, None] * N + cols[None, :], scaled, (rows[:, None] < M) & (cols[None, :] < N))


def quantize_weights(weight, device):
    # 一次只转换一个检查点投影，常驻权重为 INT8，每个输出通道有一个 FP32 比例。
    values = weight.to(device=device, dtype=torch.float32)
    scales = (values.abs().amax(dim=1, keepdim=True) / 127).clamp_min_(1e-12)
    return (values / scales + 0.5).floor_().clamp_(-127, 127).to(torch.int8), scales


def dynamic_int8_linear(x, weight, weight_scale, bias=None):
    columns = x.shape[-1]
    rows = x.reshape(-1, columns).contiguous()
    activations = torch.empty_like(rows, dtype=torch.int8)
    row_scale = torch.empty(rows.shape[0], dtype=torch.float32, device=x.device)
    _quantize_rows[(rows.shape[0],)](rows, activations, row_scale, columns, triton.next_power_of_2(columns))
    output = torch.empty((rows.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    tile_m, tile_n, tile_k = 16, 64, 64
    grid = (triton.cdiv(rows.shape[0], tile_m), triton.cdiv(weight.shape[0], tile_n))
    _int8_gemm[grid](activations, weight, row_scale, weight_scale, output,
                    rows.shape[0], weight.shape[0], columns, tile_m, tile_n, tile_k)
    if bias is not None:
        output = output + bias
    return output.reshape(*x.shape[:-1], weight.shape[0])
