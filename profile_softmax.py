import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(X_ptr, Y_ptr, n_cols, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_SIZE)
    idx = row * n_cols + cols
    mask = cols < n_cols
    x = tl.load(X_ptr + idx, mask=mask, other=-float('inf'))
    x = x - tl.max(x, axis=0)
    e = tl.exp(x)
    y = e / tl.sum(e, axis=0)
    tl.store(Y_ptr + idx, y, mask=mask)


for n_rows, n_cols in [(32, 4096), (4096, 4096)]:
    # Prepare data on the CPU so that ncu only sees the Softmax kernels.
    i = torch.arange(n_rows * n_cols)
    x = (0.1 * (i % 97 - 48)).float().reshape(n_rows, n_cols).cuda()
    out = torch.empty_like(x)

    torch.softmax(x, dim=-1, out=out)
    for warps in [1, 2, 4, 8]:
        softmax_kernel[(n_rows,)](x, out, n_cols, BLOCK_SIZE=4096, num_warps=warps)
    torch.cuda.synchronize()
