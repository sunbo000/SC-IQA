"""Portable PyTorch v1.8.1 CUDA float32 uniform generator (contiguous tensors).

Primary sources:
https://github.com/pytorch/pytorch/blob/v1.8.1/aten/src/ATen/native/cuda/DistributionTemplates.h#L27-L84
https://github.com/pytorch/pytorch/blob/v1.8.1/aten/src/ATen/native/cuda/DistributionTemplates.h#L423-L442
cuRAND curand_kernel.h curand_init/skipahead, curand_philox4x32_x.h,
curand_uniform.h in the locally supplied NVIDIA-compatible SDK.

Only original CUDA geometry/Philox math is simulated. This does not assert that
any historical author tensor was made with a particular SM geometry or SDK.
No torch, GPU, trained model, image, or author membership is required here.
"""
from functools import lru_cache
import numpy as np

U32 = np.uint64(0xffffffff)
SOURCES = [
 'https://github.com/pytorch/pytorch/blob/v1.8.1/aten/src/ATen/native/cuda/DistributionTemplates.h',
 'https://github.com/pytorch/pytorch/blob/v1.8.1/aten/src/ATen/native/cuda/DistributionUniform.cu',
]


def philox4x32_10(counter, key):
    """Vectorized Random123/cuRAND Philox4x32-10, exact unsigned arithmetic."""
    c = np.asarray(counter, dtype=np.uint64)
    if c.shape[-1] != 4:
        raise ValueError('counter last dimension must be 4')
    c0, c1, c2, c3 = (c[..., i].copy() for i in range(4))
    k0, k1 = (np.uint64(int(v) & 0xffffffff) for v in key)
    for i in range(10):
        p0 = c0 * np.uint64(0xd2511f53)
        p1 = c2 * np.uint64(0xcd9e8d57)
        c0, c1, c2, c3 = ((p1 >> np.uint64(32)) ^ c1 ^ k0,
                          p1 & U32,
                          (p0 >> np.uint64(32)) ^ c3 ^ k1,
                          p0 & U32)
        if i != 9:
            k0 = (k0 + np.uint64(0x9e3779b9)) & U32
            k1 = (k1 + np.uint64(0xbb67ae85)) & U32
    return np.stack((c0, c1, c2, c3), axis=-1).astype(np.uint32)


def launch_geometry(numel, sm_count=28, max_threads_per_sm=2048, block_size=256):
    """PyTorch1.8.1 calc_execution_policy; returned grid is number of blocks."""
    if min(sm_count, max_threads_per_sm, block_size) < 1:
        raise ValueError('positive launch dimensions required')
    if numel < 0:
        raise ValueError('negative numel')
    if numel == 0:
        return dict(block=block_size, grid=0, stride=0, counter_offset=0)
    blocks_per_sm = max_threads_per_sm // block_size
    if blocks_per_sm == 0:
        raise ValueError('max_threads_per_sm must be at least block_size')
    grid = min((numel + block_size - 1) // block_size, sm_count * blocks_per_sm)
    stride = block_size * grid
    offset = ((numel - 1) // (stride * 4) + 1) * 4
    return dict(block=block_size, grid=grid, stride=stride, counter_offset=offset)


def cuda_uniform(shape, seed=93, sm_count=28, max_threads_per_sm=2048,
                 block_size=256, offset=0, version='1.8.1'):
    """Simulate contiguous float32 torch.rand on CUDA, returning NumPy array.

    Default geometry corresponds to GTX1080Ti. torch.manual_seed before each
    rand call resets the per-generator offset to zero, as in released selector.
    Explicit offsets currently must be multiples of 4, as in this CUDA kernel.
    Version is descriptive/checking: researched1.8.1 and1.13 launch policy agree.
    """
    if version not in ('1.8.1', '1.13.0', '1.13.0a0'):
        raise ValueError('Unverified CUDA torch version: ' + version)
    if isinstance(shape, int):
        shape = (shape,)
    shape = tuple(int(i) for i in shape)
    n = int(np.prod(shape, dtype=np.int64))
    if offset < 0 or offset % 4:
        raise ValueError('offset must be a nonnegative multiple of 4')
    if n == 0:
        return np.empty(shape, dtype=np.float32)
    policy = launch_geometry(n, sm_count, max_threads_per_sm, block_size)
    stride = policy['stride']
    cycles = (n + stride * 4 - 1) // (stride * 4)
    ctr = np.empty((cycles, stride, 4), dtype=np.uint64)
    low = np.arange(cycles, dtype=np.uint64) + np.uint64(offset // 4)
    subseq = np.arange(stride, dtype=np.uint64)
    ctr[:, :, 0] = (low & U32)[:, None]
    ctr[:, :, 1] = (low >> np.uint64(32))[:, None]
    ctr[:, :, 2] = (subseq & U32)[None, :]
    ctr[:, :, 3] = (subseq >> np.uint64(32))[None, :]
    words = philox4x32_10(ctr, (int(seed) & 0xffffffff, int(seed) >> 32))
    # GPU scatters rand.{x,y,z,w} into stride-separated output intervals.
    words = words.transpose(0, 2, 1).reshape(-1)[:n]
    values = words.astype(np.float32) * np.float32(2.0 ** -32)
    values += np.float32(2.0 ** -33)
    values[values == np.float32(1)] = np.float32(0)
    return values.reshape(shape)


@lru_cache(maxsize=96)
def _cached_mask(numel, seed, probability, sm_count, max_threads_per_sm, block_size, version):
    mask = cuda_uniform(numel, seed=seed, sm_count=sm_count,
                        max_threads_per_sm=max_threads_per_sm,
                        block_size=block_size, version=version) > probability
    mask.setflags(write=False)
    return mask


def cuda_mask(shape, seed=93, probability=.5, sm_count=28,
              max_threads_per_sm=2048, block_size=256, version='1.8.1'):
    """Read-only cached boolean NumPy mask; no author indices consulted."""
    if isinstance(shape, int):
        shape = (shape,)
    shape = tuple(int(i) for i in shape)
    n = int(np.prod(shape, dtype=np.int64))
    return _cached_mask(n, int(seed), float(probability), int(sm_count),
                        int(max_threads_per_sm), int(block_size), version).reshape(shape)


if __name__ == '__main__':
    # Random123's published Philox4x32-10 known-answer tests.
    vectors = [([0,0,0,0],[0,0],[0x6627e8d5,0xe169c58d,0xbc57ac4c,0x9b00dbd8]),
               ([0xffffffff]*4,[0xffffffff]*2,[0x408f276d,0x41c83b0e,0xa20bc7c6,0x6d5451fd])]
    for counter,key,expected in vectors:
        got = philox4x32_10(counter,key)
        assert np.array_equal(got,np.asarray(expected,dtype=np.uint32)),(got,expected)
    print('Philox4x32-10 known answer vectors pass')
    print('cuda_uniform(8, seed=93):',cuda_uniform(8).tolist())
