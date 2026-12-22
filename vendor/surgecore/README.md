# surgecore (Rust-only subset)

`src/engine` and `src/kv` are unmodified from [EasyDeL](https://github.com/erfanzar/EasyDeL/tree/bd9785dd4bee2aa4e6400714b999eca3275d70d8/libs/surgecore/src), commit `bd9785dd4bee2aa4e6400714b999eca3275d70d8`. Copyright 2026 The EASYDEL Author @erfanzar (Erfan Zare Chavoshi). Apache-2.0; see [LICENSE](../../LICENSE).

This package supplies its own minimal manifest and Rust library root instead of the upstream Python `cdylib`. It omits the Python bindings and payload preparation. Keep the upstream module trees intact when refreshing the snapshot, and run their tests as well as eMLX's.

The two `tests/data/engine_goldens*.npz` scheduler replay fixtures are from the same revision. From the eMLX root, run `cargo test --release --locked -p surgecore --lib` for the upstream suite, then `cargo test --release --locked --test scheduler` for the adapter. Keep eMLX-specific request and decoder behavior in the adapter, not in this snapshot.
