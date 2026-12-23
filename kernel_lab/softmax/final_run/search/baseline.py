import triton
import triton.language as tl

@triton.jit
def softmax(X, Y, M, N):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    idx = row * N + col
    x = tl.load(X + idx, mask=(row < M) & (col < N), other=-float('inf'))
    z = x - tl.max(x, axis=0)
    e = tl.exp(z)
    denom = tl.sum(e, axis=0)
    out = e / denom
    tl.store(Y + idx, out, mask=(row < M) & (col < N))
