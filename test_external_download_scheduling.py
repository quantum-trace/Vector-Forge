import ast
import os
import time

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

source = Path("external_retrieval.py").read_text()

tree = ast.parse(source)

node = next(
    node for node in ast.walk(tree)
    if isinstance(node, ast.FunctionDef)
    and node.name == "download_batches"
)

delays = [
    2.0, 0.2, 0.2, 0.2,
    2.0, 0.2, 0.2, 0.2,
    2.0, 0.2, 0.2, 0.2,
]

unique_candidates = list(range(len(delays)))

failed_candidates = {3, 9}


def safe_fetch(item):

    time.sleep(delays[item])

    if item in failed_candidates:
        return None

    return f"image-{item}".encode()


module = ast.Module(
    body=[node],
    type_ignores=[]
)

ast.fix_missing_locations(module)

exec(
    compile(module, "<download_test>", "exec"),
    globals()
)


def run(enabled):

    os.environ["VF_FAST_DOWNLOAD"] = str(int(enabled))

    started = perf_counter()

    results = list(download_batches())

    elapsed = perf_counter() - started

    return results, elapsed


original, original_time = run(False)

optimized, optimized_time = run(True)

print("\n===== FINAL RESULTS =====")

print("Original seconds:", original_time)
print("Optimized seconds:", optimized_time)
print("Speedup:", original_time / optimized_time)

print("Original results:", original)
print("Optimized results:", optimized)

print("Identical results:", original == optimized)

assert original == optimized
assert len(optimized) == 10
assert optimized_time < original_time

print("\nALL DOWNLOAD SCHEDULING TESTS PASSED")
