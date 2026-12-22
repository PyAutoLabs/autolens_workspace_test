"""
Joint Inversion: Timings
========================

The compile time and time per call of the jitted joint likelihood, for 2, 4 and 8 exposures. The times are written to
`output/multi_dataset/joint/timings.json` and are for information: nothing is asserted about them.

It is not in `smoke_tests.txt`, because it asserts nothing that `parity.py` does not.

PyAuto keeps compiled functions on hard-disk between runs, so that cache is switched off here to time a real compile.
Two runs on a laptop CPU on 2026-12-22 gave:

| Exposures | Compile and first call | Each later call |
|---|---|---|
| 2 | 4 to 8 s | 0.2 s |
| 4 | 5 to 8 s | 0.4 s |
| 8 | 14 to 16 s | 0.6 to 1.0 s |

    python scripts/multi_dataset/joint/timings.py

__Env__

Test-harness configuration (PyAutoHands docs/env_profile_redesign.md §10). Times are only meaningful at full size.

ENV: jax full_datasets
"""

import json
import time
from pathlib import Path

import jax
import numpy as np

import joint_util as util

jax.config.update("jax_enable_compilation_cache", False)

TOTAL_LIST = [2, 4, 8]
CALLS = 5

results = []

for total in TOTAL_LIST:
    dataset_model_list = util.dataset_model_list_from(total=total)
    dataset_list = util.dataset_list_from(dataset_model_list=dataset_model_list)
    adapt_images = util.adapt_images_from(dataset=dataset_list[0])
    model = util.joint_model_from(
        adapt_images=adapt_images, dataset_model_list=dataset_model_list
    )
    func, vector = util.jitted_log_likelihood_from(
        analysis=util.joint_analysis_from(
            dataset_list, adapt_images, model, use_jax=True
        ),
        model=model,
    )

    start = time.perf_counter()
    log_likelihood = float(func(vector))
    first_call = time.perf_counter() - start

    call_list = []
    for _ in range(CALLS):
        start = time.perf_counter()
        func(vector).block_until_ready()
        call_list.append(time.perf_counter() - start)

    assert np.isfinite(log_likelihood)

    results.append(
        {
            "exposures": total,
            "compile_and_first_call_s": first_call,
            "call_s": float(np.median(call_list)),
        }
    )
    print(
        f"{total} exposures: compile and first call {first_call:.1f} s, "
        f"then {results[-1]['call_s']:.2f} s per call",
        flush=True,
    )

output_path = Path("output") / "multi_dataset" / "joint"
output_path.mkdir(parents=True, exist_ok=True)
(output_path / "timings.json").write_text(json.dumps(results, indent=4))
