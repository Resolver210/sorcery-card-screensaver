"""infra_decode_pool - worker processes on pipes, drained by the main (render) thread.

Why not concurrent.futures? Its result handler is a *thread*; pygame's vsync'd
Renderer.present() holds the GIL while waiting for vblank, starving that thread
(measured ~1k vs ~3M wake-ups/s, i.e. ~15 vs ~108 decodes/s). Here the render loop
calls drain(deadline) between frames, so no helper thread is needed.

    pool = DecodePool(func, workers=6, depth=3)     func(*args) must be a top-level function
    pool.submit(job_id, *args)  -> False when all workers are busy (depth tasks each)
    for job_id, result, error in pool.drain(time.perf_counter() + 0.0015): ...
    pool.close()
Workers run at below-normal priority on Windows. Create the pool *before* opening
windows (spawning processes can steal focus). Guard your script with
`if __name__ == "__main__":` (Windows spawn start method).
"""
import ctypes
import multiprocessing
import os
import time

from gfx_core import Module, register


def _worker_loop(conn, func):
    if os.name == "nt":
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)   # BELOW_NORMAL_PRIORITY_CLASS
    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            break
        if msg is None:
            break
        job_id, args = msg
        try:
            result, err = func(*args), None
        except Exception as e:
            result, err = None, repr(e)
        try:
            conn.send((job_id, result, err))
        except (OSError, EOFError):
            break


@register
class DecodePool(Module):
    NAME = "infra_decode_pool"
    KIND = "infra"

    def __init__(self, func=None, workers=None, depth=3, enabled=True):
        super().__init__(enabled=enabled)
        ctx = multiprocessing.get_context("spawn")
        self.depth = depth
        self.workers = []
        for _ in range(workers or max(2, (os.cpu_count() or 4) // 4)):
            here, there = ctx.Pipe(duplex=True)
            proc = ctx.Process(target=_worker_loop, args=(there, func), daemon=True)
            proc.start()
            there.close()
            self.workers.append([proc, here, 0])

    def free_slots(self):
        return sum(self.depth - w[2] for w in self.workers)

    def submit(self, job_id, *args):
        w = min(self.workers, key=lambda w: w[2])
        if w[2] >= self.depth:
            return False
        w[1].send((job_id, args))
        w[2] += 1
        return True

    def drain(self, deadline=None):
        out = []
        deadline = deadline if deadline is not None else time.perf_counter() + 0.0015
        for w in self.workers:
            while w[2] and w[1].poll():
                out.append(w[1].recv())
                w[2] -= 1
                if time.perf_counter() > deadline:
                    return out
        return out

    def close(self):
        for proc, conn, _ in self.workers:
            try:
                conn.send(None)
            except OSError:
                pass
        for proc, conn, _ in self.workers:
            proc.join(0.5)
            if proc.is_alive():
                proc.terminate()
            conn.close()
