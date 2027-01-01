"""Print everything needed to debug the work machine. Paste the output back."""
import os
import platform
import subprocess
import time
import traceback


def section(name, fn):
    try:
        print(f"[ok]   {name}: {fn()}")
        return True
    except Exception as e:
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")
        traceback.print_exc(limit=-2)
        return False


def system():
    ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    return f"{platform.platform()}, {len(os.sched_getaffinity(0))} CPU threads, {ram:.0f} GiB RAM"


def gpu():
    q = "--query-gpu=name,driver_version,memory.total,memory.used"
    return subprocess.check_output(["nvidia-smi", q, "--format=csv,noheader"], text=True).strip()


def torch_cuda():
    import torch
    x = torch.randn(2048, 2048, device="cuda", requires_grad=True)
    (x @ x).sum().backward()
    torch.cuda.synchronize()
    return f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}"


def simulator():
    import numpy as np
    from maniflow.env import MetaWorldEnv
    env = MetaWorldEnv("assembly", device="cuda:0", num_points=512)
    obs = env.reset()
    assert obs["image"].std() > 1, "rendered image is blank"
    assert np.abs(obs["point_cloud"]).sum() > 0, "point cloud is empty"
    t = time.perf_counter()
    for _ in range(50):
        env.step(env.action_space.sample())
    return f"MetaWorld renders, {50 / (time.perf_counter() - t):.1f} env steps/s"


results = [section(f.__name__, f) for f in (system, gpu, torch_cuda, simulator)]
print("ALL CHECKS PASSED" if all(results) else "SOME CHECKS FAILED")
raise SystemExit(not all(results))
