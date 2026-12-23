import triton
import triton.language as tl

@triton.jit
def softmax(X, Y, M, N):
    row = tl.program_id(0) * 8 + tl.arange(0, 8)[:, None]
    col = tl.arange(0, 128)[None, :]
    idx = row * N + col
    x = tl.load(X + idx, mask=(row < M) & (col < N), other=-float('inf'))
    z = x - tl.max(x, axis=1)[:, None]
    e = tl.exp(z)
    denom = tl.sum(e, axis=1)[:, None]
    out = e * (1.0 / denom)
    tl.store(Y + idx, out, mask=(row < M) & (col < N))
