# CNN vs. HDC on Apple Neural Engines

Benchmarks a VGG-style CNN against hyperdimensional computing (HDC) on Apple devices
(iPhone 16 Pro, iPad Pro M4, Apple Watch SE 3) across the CPU, GPU and Neural Engine (ANE),
on four datasets: scikit-learn digits, MNIST, CIFAR-10 and CIFAR-100. Measures inference time
and energy. Extends Suresh Babu, Shahryar, and Morris (2026), "Hyperdimensional Computing on
Apple Neural Engine Chips".

**Student:** Nikita Sharma · **Faculty mentor:** Dr. Justin Morris · **Student mentor:** Srivatsan Suresh Babu
California State University San Marcos

## Main result

On the iPad (average of batch sizes 512 to 2048), the CNN uses **2.3 to 35 times more energy per
image** than HDC on every chip. HDC on the CPU uses less energy than the CNN on the Neural Engine,
and HDC on the Neural Engine is the most efficient setting overall.
See `figures/poster/` and `poster/HDC-ANE_poster.pdf`.

## Pipeline

1. **Train and convert** (`build_models.py`): trains the CNN and HDC models for one dataset and
   saves one Core ML model per batch size (2 to 2048), plus the test set
   (`test_X.f32`, `test_y.i32`, `meta.json`).
2. **Dimensionality sweep** (`build_hdc_dims.py`): HDC at D = 500 to 10,000, batch 256.
3. **Benchmark on device** with the same app code for both models (`ios/`): a warm-up pass,
   then timed passes for each model × compute unit × batch size, with a "hold" window for power
   measurement. Results are saved as CSV.
4. **Measure power** on iPhone/iPad with the on-device Power Profiler (Performance Trace).
   On the Apple Watch (no Power Profiler), energy is estimated from battery drain
   (`ios/DrainTestView.swift`).
5. **Analyze** the traces against the CSVs to get energy per image (`results/analysis/`).

## Files

| Path | What it is |
| --- | --- |
| `build_models.py` | Trains CNN + HDC (`--dataset digits\|mnist\|cifar10\|cifar100`) and exports Core ML models |
| `build_hdc_dims.py` | HDC dimensionality sweep (D = 500 ... 10,000) at batch 256 |
| `ios/ContentView.swift` | iPhone/iPad benchmark app |
| `ios/WatchContentView.swift` | Apple Watch benchmark app |
| `ios/DrainTestView.swift` | Apple Watch battery-drain energy test (one setting for up to 55 min) |
| `analysis/cnn_vs_hdc_graphs.ipynb` | Colab notebook: reads the CSVs and traces, computes energy per image, makes all graphs |
| `analysis/hdc_accuracy_check.py` | Colab check of HDC accuracy: one pass vs. retraining vs. non-linear encoding |
| `results/iphone/`, `results/ipad/` | Benchmark CSVs and Power Profiler traces (`traces/*.atrc`), plus the dimensionality sweep (`dimsweep/`) |
| `results/analysis/` | Energy per image for every test, best settings, dimensionality sweep |
| `results/watch/` | Apple Watch timing CSVs and battery-drain results |
| `figures/` | Poster figures and per-dataset energy, timing and dimensionality graphs |
| `poster/` | CSUSM Student Poster Showcase poster (Dec 2026) |
| `cnn_digits.py`, `export_digits.py`, `bench.swift`, `run_power.sh` | Earlier Mac command-line version (digits only) |
| `reference/sri/` | Sri's original HDC scripts |

Models and test-set files are not stored in the repo. Re-create them with `build_models.py`.

## Usage

```
pip install torch==2.7.0 torchvision==0.22.0 coremltools==9.0 scikit-learn numpy pandas
python build_models.py --dataset mnist
python build_hdc_dims.py --dataset mnist
```

For the Apple Watch, compile the models first (Core ML cannot compile on watchOS):

```
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
cd Datasets/mnist
find . -name "*.mlpackage" -exec sh -c 'xcrun coremlcompiler compile "$1" "$(dirname "$1")"' _ {} \;
```

## Accuracy note

The HDC accuracy in `results/analysis/accuracy_table_one_pass_hdc.csv` uses one-pass training
without retraining (MNIST 76.6%, CIFAR-10 28.6%). `analysis/hdc_accuracy_check.py` shows that
retraining raises MNIST to 91.5% (92.8% with non-linear encoding), while CIFAR-10 stays near 31% on
raw pixels. Retraining only changes the class hypervectors, so the energy and timing results are
unchanged. Accuracy was left off the poster until this is resolved.

## Status

| Device | Timing | Energy |
| --- | --- | --- |
| iPhone 16 Pro | All 4 datasets | Power Profiler (GPU readings look too low, not used) |
| iPad Pro M4 | All 4 datasets + dimensionality sweep | Power Profiler |
| Apple Watch SE 3 | All 4 datasets | Battery-drain test on MNIST in progress |
| Mac mini | Digits (CLI) | On hold |
