"""Keeps torch and numpy from starting far more CPU threads than the machine can run."""
import torch
from threadpoolctl import ThreadpoolController

MAX_CPU_THREADS = 4  # the heavy work is on the GPU; more threads than this gave no speedup


# torch and numpy's BLAS each start a thread per core they can see. In a container that sees 128 cores but may only use
# 13, the threads fight each other and get throttled, which slowed every stage down. Never raises a lower limit
def limit_cpu_threads(n=MAX_CPU_THREADS):
    if torch.get_num_threads() > n:
        torch.set_num_threads(n)
    for lib in ThreadpoolController().lib_controllers:
        if lib.num_threads > n:
            lib.set_num_threads(n)
