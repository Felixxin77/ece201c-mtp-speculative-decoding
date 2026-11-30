from extended_timing import (
    GemmProblemSpec,
    _GEMM_KERNEL_CATALOG,
    _grid_accounting,
    _traffic_accounting,
)


def test_traffic_rounds_each_full_and_partial_tile_to_sectors():
    kernel = _GEMM_KERNEL_CATALOG[3]  # CTA tiles are 128 × 64 × 32.
    problem = GemmProblemSpec(batch=2, m=129, n=65, k=33)
    traffic = _traffic_accounting(problem, kernel, _grid_accounting(problem, kernel))

    a_bytes = 2 * (8192 + 256 + 64 + 32)
    b_bytes = 2 * (4096 + 128 + 64 + 32)
    d_bytes = 2 * (16384 + 256 + 128 + 32)
    assert traffic.a_dram_unique_bytes == a_bytes
    assert traffic.b_dram_unique_bytes == b_bytes
    assert traffic.d_store_transaction_bytes == d_bytes
    assert traffic.dram_unique_bytes == a_bytes + b_bytes + d_bytes
    assert traffic.l2_requested_bytes == 2 * a_bytes + 2 * b_bytes + d_bytes
