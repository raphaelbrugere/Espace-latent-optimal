"""Download every small-league dataset through the arena code (run from projects/lejepa_arena)."""
import time
from arena.tasks import TASKS, get_task, pretraining_images

t0 = time.time()
print("pretraining pool (imagenette train):", len(pretraining_images()), flush=True)
for name in TASKS:
    task = get_task(name)
    sizes = {s: len(task.eval_dataset(s)) for s in ("train", "val", "test")}
    print(f"{name}: {sizes}  ({time.time() - t0:.0f}s)", flush=True)
    x, _ = task.eval_dataset("val")[0]
    print(f"   sample shape {tuple(x.shape)}", flush=True)
print("done")
