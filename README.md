# Geosun Splat (`GeosunSplat`)

Native C++23 / CUDA 3D Gaussian Splatting trainer and interactive D3D11 viewer (`GeosunSplat`).

Derived from [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) and slimmed/customized for fast GUT + MRNF/MCMC 3DGS training and visualization on Windows (GUI + headless CLI) and Linux (headless CLI).

## Workflow

`GeosunSplat` operates directly on a dataset directory (with `scene.dat` auto-policy and optional `--config` JSON override) and writes results directly into an output directory (`.ply`, `.sog`, `.resume`), without global user profile directories or intermediate `.licht` project files:

```powershell
# Launch GUI viewer / interactive trainer
GeosunSplat.exe
GeosunSplat.exe path\to\dataset

# Headless training (uses built-in tuned defaults; optional --config path\to\override.json and --gpu <index>)
GeosunSplat.exe --headless -d path\to\dataset -o path\to\output --export ply
```

### Runtime Logs

Session and crash logs never write to `%USERPROFILE%/.lichtfeld` or `%LOCALAPPDATA%`. Log directory resolution follows this priority:
1. `--log-file <path>` (writes session/crash logs in its parent directory)
2. `GSPLAT_LOG_DIR` environment variable
3. `<output>/logs/` when `-o` / `--output-path` is provided
4. `<exe_dir>/logs/` (falls back cleanly to console-only if the directory is not writable)

`--version` and `--help` exit before initializing file logging and create no log files.

## Building (Windows)

Initialize an MSVC x64 UTF-8 environment (`chcp 65001`) with `VCPKG_ROOT` set. Both Windows presets disable compiler caching (`ENABLE_COMPILER_CACHE=OFF`) so Ninja tracks `/showIncludes` header dependencies reliably:

```cmd
:: Build GUI + headless executable (build-windows-release\GeosunSplat.exe)
scripts\build-windows-release.cmd

:: Build and run CTest suite in the same build directory (reusing all objects)
scripts\build-windows-release.cmd test
```

### Packaging OEM Delivery Trainer (`windows-delivery`)

```cmd
:: Build multi-SM gs_train.exe (SM 80+ PTX + SASS 86/89/120) and create zip + sha256
scripts\package-windows-trainer.cmd [output-dir]
```

## License & Attribution

`GeosunSplat` is licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** together with the **LichtFeld Studio NVIDIA GPU Library Exception v1.0** (`LICENSE`, `LICENSE-EXCEPTION.txt`, `THIRD_PARTY_LICENSES.md`, and `resources/licenses/`).

Copyright (c) 2026 Geosun. Derived from LichtFeld Studio (Copyright (c) LichtFeld Studio Authors).
