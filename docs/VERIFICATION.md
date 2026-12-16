# How we verified the code

Run `python -m unittest discover -v` from the repository root. The current suite adds two command-line checks to the original 23 tests. The Numba comparison is optional. To audit the published speedups directly from the raw timing logs, run `python results/team/verify.py`.

## Numerical contract

Each token vector comes with eight expert IDs and eight routing coefficients. Compute each expert output, apply its original coefficient and accumulate in router order. The result must preserve the input shape and contain finite FP32 values.

```text
out[row] = sum(gate[row, k] * expert[ids[row, k]](../x[row]) for k in router_order)
```

A changes when weights are read and expanded. B reorders assignments. C schedules workers and changes how BF16 becomes FP32. Every method implements the same formula.

## Tests and failure modes

| Check | How to repeat | What it detects |
|---|---|---|
| Two rows, three experts and distinct coefficients | `python -m unittest -v tests.test_verification` | All seven methods must produce `[[15, 25], [-3.75, -7.5]]` and the expected expansion counts. Reversing coefficients must make validation fail. |
| LRU and LFU | `python -m unittest -v tests.test_a` | Incorrect eviction, tie handling, future information and state leakage between calls. |
| Sorting and scatter | `python -m unittest -v tests.test_b` | Missing or duplicated assignments, incorrect inverse permutation, lost coefficients and swapped rows. |
| Threads | `python -m unittest -v tests.test_c` | Multiple writers, slot budget violations and hidden worker failures. The scheduler check repeats each setting ten times. |
| Public benchmark | `python -m unittest -v tests.test_cli` | Four tokens share eight experts. Serial must expand 32 times, grouping eight times and the fused path zero times. Every output must still match. |
| BF16 and Numba | `python -m results.C.jit.check` | Compare packed and FP32 inputs against NumPy products at four dimensions and batches of 1–8 rows. Then check the full expert branch across schedules, inputs and worker counts. Requires Numba. |
| Real weights and independent library | [Prepare MedGemma](MEDGEMMA.md) and [run the shared test](PROTOCOL.md) | Compare both serial NumPy and optimized outputs with the saved eager PyTorch computation from Hugging Face Transformers. |

In the hand calculation, the three experts take `[1, z]` and return `10*z` times `[1, 0]`, `[0, 1]` and `[1, 1]` respectively. For row one, z=2, expert order `[2, 0, 1]` and coefficients `[0.5, 0.25, 0.75]` give `[10, 10] + [5, 0] + [0, 15] = [15, 25]`. We specified this answer before calling the solvers.

Check each element against `abs(actual - expected) <= 2e-5 + 2e-5 * abs(expected)`. The absolute tolerance covers near-zero values and the relative tolerance scales with magnitude. BLAS and JIT operation order can affect low FP32 bits. A coefficient swap changes the answer and fails the check.

Each C task owns a private slot for expanded weights. Each `(row, k)` has one writer. The main thread waits for all `future.result()` calls before reading the shared array for weighting. Tests check ownership and exception propagation and repeat the computation.

## Which evidence applies to which run?

The integrated build passed 23 unit tests on Mac and Ryzen. On each CPU the Numba check also passed 324 paired branch calls, 32 matrix comparisons and six invalid-input checks. Recomputing ten Transformers cases on Mac returned the same values in the same order.

- **5,150 five-layer replay timings** on M5 and Ryzen were checked against serial NumPy. We compared the reference independently with eager Transformers at ten fixed points, one per phase and layer. Maximum absolute deviation there was about 1.19 × 10⁻⁷. [Numerical audit](../results/team/benchmark/transformers-check.csv)
- **120 additional distinct and shared-prefix timings** were checked directly against saved Transformers outputs. SHA-256 hashes identify weights, inputs and reference. [Data and conditions](../results/team/README.md)
- **441 additional held-out layer-zero measurements** passed comparison with Transformers on Mac with maximum absolute error at most 7.75 × 10⁻⁷. Positions 17–28 come from the same synthetic texts. [Layer-zero results](../results/team/held-out/README.md)

Check work counts separately. Serial expands once per assignment and the dictionary once per distinct expert at each step. Warm up separately, randomize method order and verify outputs outside the timer. The summary rejects missing, duplicate and unexpected rows.

## A 40-second explanation for the presentation

> We started from a small example with a hand-calculated answer. Every implementation had to match that answer and its expected number of weight expansions. A deliberate routing-weight swap failed the check. We tested cache eviction, inverse permutation and worker ownership separately. On MedGemma, we checked the five-layer replay against serial NumPy and cross-checked ten points with Hugging Face Transformers. The held-out layer-zero run and the shared-prefix experiment used the Transformers reference directly. We checked the input and code hashes so the tables identify the experiment that produced them.

The first slide discloses AI assistance. The formula, hand calculation, independent library and deliberate failure tests support our numerical checks. The measured gains apply to MedGemma’s expert branch. Testing end-to-end speed requires a full engine run with the modified kernel.
