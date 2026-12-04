<table>
<tr>
<td width="88" valign="middle"><img src="assets/tridentix-logo.svg" width="80" height="80" alt="Tridentix logo"></td>
<td valign="middle">

# Tridentex (`tdx`)

Open-source systems language written in Rust for deterministic workloads: bounded actor runtime, exact-money blockchain primitives, and self-contained tensor/AI ops — all on `.trix` sources.

</td>
</tr>
</table>

[![Built with Rust](https://img.shields.io/badge/built%20with-Rust-orange?logo=rust&logoColor=white)](Cargo.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![Source format: .trix](https://img.shields.io/badge/source-.trix-informational)](examples/)

**[Overview](#overview) · [Blockchain](#blockchain-capabilities) · [AI / tensors](#ai-capabilities) · [Quick start](#quick-start) · [Benchmarks](#benchmarks)**

## Overview

Tridentix (`tdx`) is a high-performance, zero-GC systems language and low-latency message broker engine. Programs are written in `.trix` (significant-indentation syntax), checked by a dedicated frontend (lexer, parser, AST, borrow checker), and run on an actor runtime with bounded MPSC mailboxes, an M:N scheduler, and Erlang-style supervisors.

Two backends share the same frontend:

- **Interpreter** (default) — full language: actors, structs, enums, closures, stdlib, crypto, AI primitives.
- **LLVM 20 codegen** (optional, `--features llvm`) — JIT (`build`) and AOT (`aot`) for the core numeric subset.

The memory model uses isolated actor heaps, move semantics for tensors, and refcounted cells with weak back-edges. There is no tracing collector and no stop-the-world pause on the dispatch path.

## Status

| Component | Role |
| --- | --- |
| Lexer / parser / AST | Indentation-significant Tridentix grammar (`.trix`) |
| Type checker + borrow checker | Types, `mut` enforcement, tensor move/exclusivity, scope-bounded borrows |
| Interpreter | Actors, supervisors, stdlib, crypto, AI primitives |
| LLVM 20 codegen | Optional (`--features llvm`): JIT (`build`) and AOT (`aot`) |
| Runtime | Scheduler, bounded MPSC mailbox table, C ABI for native actors |
| Crypto module (`compiler/crypto.rs`) | BigInt, fixed-point, hashes, Merkle, ed25519 |
| AI module (`compiler/ai.rs`) | Tensors, matmul, reductions, token/chunk pipeline, vector math |

## Quick start

```bash
# Default build: interpreter + runtime. No system LLVM required.
cargo build --release

# Optional LLVM 20.1 JIT/AOT backend (llvm-config-20). Do not use LLVM 18.
# export LLVM_SYS_201_PREFIX=/usr/lib/llvm-20
# cargo build --release --features llvm

cargo run --release --bin tridentix -- parse examples/hello.trix
cargo run --release --bin tridentix -- check examples/hello.trix
cargo run --release --bin tridentix -- run   examples/hello.trix
cargo run --release --bin tridentix -- run   examples/broker_service/main.trix
cargo run --release --bin tridentix -- run   examples/actor_supervisor/main.trix
cargo run --release --bin tridentix -- run   examples/blockchain.trix
cargo run --release --bin tridentix -- run   examples/ai_heavy.trix
cargo run --release --bin tridentix -- build examples/arithmetic_loop.trix
```

Docker (Rust nightly + LLVM 20):

```bash
docker compose up --build
```

## Blockchain capabilities

Exact math and verification primitives live in `compiler/crypto.rs`; all are deterministic — no unseeded randomness, no float rounding in money paths.

| Area | Builtins |
| --- | --- |
| Big integers | `bigint()`, `bigint_add/sub/mul/div/mod`, `bigint_neg/abs/cmp/pow/to_str/to_hex/to_int/gcd` — native `+ - * /` and comparisons work; mixed int/bigint ops are rejected |
| Fixed-point | `fixed()` (scale 1e8; int/bigint/exact-string only — floats rejected), `fixed_add/sub/mul/div/cmp` (truncate toward zero, i128-checked), `fixed_to_str/to_float/to_int`, `fixed_from_float` (explicit display-only opt-in) |
| Hashes | `sha256`, `keccak256` (pre-NIST, Ethereum-style), `blake3`, `stable_hash` (canonical-encoding commitment) |
| Merkle | `merkle_root`, `merkle_proof`, `merkle_verify` — domain-separated sha256 (`0x00` leaf / `0x01` node), odd-tail duplication, empty-list root documented |
| Signatures | `ed25519_keypair` (seed-deterministic), `ed25519_sign`, `ed25519_verify`, `ed25519_verify_batch` (sequential fail-fast — no batch-crypto speedup) |
| Batch/state | `batch_map`, `batch_filter`, `batch_all`, `batch_any`, `map_diff` (`added`/`removed`/`changed`), `payments_apply` (atomic batch payments), `logs_index` (event grouping), `state_equal` (strict canonical equality) |

Guards: `bigint_pow` caps exponent and pre-bounds result size; `bigint_to_int` is checked; division by zero errors; floats and float-backed tensors are **rejected** from `canonical_bytes`/`stable_hash`/Merkle paths so rounding/NaN can never enter state roots or proofs; maps iterate in insertion order (`IndexMap`) so `map_keys`/`json_stringify` are deterministic. `payments_apply` validates the whole batch before producing a new balances map — the first violation errors and nothing is applied.

## AI capabilities

Tensor and text primitives live in `compiler/ai.rs`; pure Rust, no external runtime dependencies.

| Area | Builtins |
| --- | --- |
| Tensor creation | `tensor()` (nested lists → n-D shape), `tensor.zeros/ones/full/rand/randint` (seeded RNG) |
| Shape ops | `tensor.shape/reshape/flatten/transpose/slice/slice_axis` |
| Elementwise | `tensor.add/sub/mul/div/neg` — tensor⊗tensor or tensor⊗scalar; also native `+ - * /` |
| Reductions | `tensor.sum/mean/max/min`, `tensor.softmax` (max-subtracted) |
| Linear algebra | `tensor.dot`, `tensor.matmul` (1-D/2-D cases) |
| Conversion | `tensor.to_list`, `tensor.to_ints` (exact-int64 guard) |
| Text pipeline | `str_tokens`, `str_bytes`/`bytes_str`, `str_chunks` (sliding windows), `list_chunk`, `list_window` |
| Vectors | `vec_dot`, `vec_l2_norm`, `cosine_similarity`, `vec_normalize` |

Safety: every op bounds-checks shapes, rejects NaN/Inf inputs, caps tensor size (16M elements), and honors `TRIDENTIX_STEP_LIMIT` for long-running loops.

## Language surface

Tridentix is not a Rust, Python, or Elixir dialect. The grammar uses significant indentation, `fn`/`actor`/`supervisor` declarations, `on receive`, `spawn`/`send`, and `match` with `=> :` arms.

```
actor TopicHub:
    on receive(msg):
        print(msg)

fn main():
    let h = spawn TopicHub()
    send(h, 1)
```

Determinism: `rand_new(seed)` produces a reproducible SplitMix64 stream (`rand_int/rand_float/rand_bool/rand_choice`); map iteration order is insertion order. `TRIDENTIX_STEP_LIMIT` (default 200,000; `0` disables) bounds interpreter steps so runaway loops error instead of hanging.

## Benchmarks

The in-tree harnesses (`cargo bench`) measure the runtime path directly: bounded MPSC mailbox, no tracing GC. Measured on a Windows dev host (release build, repeated runs):

| Metric | Tridentix (measured) |
| --- | ---: |
| Ping-pong dispatch | **~130–390 ns/msg** (N=50,000, single-shot loop; varies with host load) |
| Sustained throughput | **~4–7M msg/s** (N=200,000, bound=128) |
| GC / pause model | **Zero tracing GC** — refcounted cells + bounded mailboxes |

These are single-run microbenchmarks, not percentile-graded results; numbers vary by host. The harnesses do not currently measure P50/P99 latencies or spawn cost — treat any such figures as unverified until the harness grows percentile support. Reproduce with:

```bash
cargo bench --bench dispatch_latency
cargo bench --bench mailbox_throughput
```

## Repository layout

```
compiler/          # Lexer, parser, AST, type/borrow checkers, interpreter,
                   # LLVM 20 codegen (optional), crypto.rs, ai.rs, stdlib
runtime/           # Scheduler, bounded MPSC mailbox, supervisors, C ABI
examples/          # Sample applications (Tridentix syntax)
docker/            # Container image (compose file at repo root)
tests/             # Compiler pipeline and runtime tests
benches/           # Dispatch latency and mailbox throughput harnesses
assets/            # Branding assets
tooling/vscode-tridentix/  # VS Code grammar
LICENSE            # Apache-2.0
rust-toolchain.toml
CONTRIBUTING.md
README.md
```

## Tooling

- `tridentix` / `trix` — parse, check, run, build (JIT), aot
- `pkg` — init, build, run, test, deps, doc
- `tridentix-lsp` — diagnostics, hover, completion
- VS Code grammar: `tooling/vscode-tridentix`

## License

Apache License 2.0. See `LICENSE`.

