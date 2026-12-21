.PHONY: check fmt test doctest doc \
        test-remote test-tracing test-no-graph test-no-graph-1 test-no-graph-2 \
        coverage coverage-summary coverage-ci \
        coverage-archive coverage-shard coverage-report coverage-unpack coverage-gate \
        bench bench-quick miri asan kani ci clean \
        public-api public-api-update api-parity api-parity-update \
        version-sync release-prep doc-check bench-gate readme-charts \
        python-test python-typecheck python-wheel python-examples-test \
        node-test node-build node-verify node-example

# Import layout: group into std / external / crate blocks and merge each
# crate into one `use` tree.
RUSTFMT_OPTS := imports_granularity=Crate,group_imports=StdExternalCrate

check:
	cargo fmt --all -- --check --config $(RUSTFMT_OPTS)
	cargo clippy --all-targets --features test-helpers,graph-index -- -D warnings
	# The `remote` transport is off in the shipped library, so the line above
	# never lints it. Lint it explicitly (alongside `test-helpers`) or it rots.
	cargo clippy --all-targets --features test-helpers,graph-index,remote -- -D warnings
	# `graph-index` is off by default, and the lanes that build without it
	# (doctest, remote, storage, the recall tests) deny warnings too: an item
	# only the feature uses must be gated with it, or those lanes see dead
	# code. Lint the feature-off build so that surfaces here, not there.
	cargo clippy --all-targets --features test-helpers -- -D warnings
	# The lines above lint the ROOT package only: this workspace has a root
	# package, so a bare `cargo clippy` selects it and nothing else, and
	# `infino-bench-utils` — the other member, where every bench and the FTS
	# quality oracle live — is never built. It went uncompiled for days after
	# #753 gave phrases their offsets and left the oracle handing
	# `Vec<Vec<String>>` to a `&[Phrase<String>]`; `make check` stayed green on
	# main the whole time. Its own `--all-targets` is what catches that, and the
	# feature is namespaced because the flag names a feature of `infino`, not of
	# this member.
	cargo clippy -p infino-bench-utils --all-targets --features infino/test-helpers -- -D warnings
	# `detailed-tracing` and `metering` are off by default, so neither line
	# above compiles the `tracing::instrument` attributes they gate. Those
	# attributes name a function's parameters, so a signature change breaks
	# them while every default build stays green — and the break only
	# surfaces in a downstream build that turns the feature on. Check them
	# here instead of finding out there.
	cargo check --features metering,detailed-tracing,graph-index
	cargo check --features work-counts
	$(MAKE) api-parity
	$(MAKE) version-sync
	$(MAKE) bench-gate
	$(MAKE) doc-check

# Apply formatting, including the import-layout rules above.
fmt:
	cargo fmt --all -- --config $(RUSTFMT_OPTS)

# Public-API surface guard. Regenerates the curated public surface and
# fails if it drifts from the committed `public-api.txt` snapshot. The
# surface is taken WITHOUT `test-helpers`, so the internal modules — which
# are `pub` only under that feature — stay off the contract. Any intended
# surface change must land alongside a `make public-api-update` in the
# same commit, so the diff is reviewed like any other contract change.
# Requires the nightly toolchain and `cargo install cargo-public-api`.
public-api:
	cargo public-api --simplified > /tmp/infino-public-api.current
	diff -u public-api.txt /tmp/infino-public-api.current \
	  || { echo "Public API drifted. Review, then run 'make public-api-update'."; exit 1; }

public-api-update:
	cargo public-api --simplified > public-api.txt

# Binding-parity guard: every public operation method in public-api.txt must be
# wrapped by BOTH the Node and Python bindings, or be listed as exempt in
# api-parity.txt. Catches a new engine method — or a changed signature — that
# never reaches the bindings. Pure Python 3; no toolchain needed.
api-parity:
	python3 scripts/check_api_parity.py

api-parity-update:
	python3 scripts/check_api_parity.py --update

# Regenerate docs/assets/readme/*.svg from scripts/readme_charts/bench_data.py.
readme-charts:
	python3 scripts/readme_charts/generate.py

# Version-sync guard: the crate and both bindings must sit on one
# `major.minor` release line (patch is independent per package), the
# `infx-*` platform pins must track the Node package version, and each
# Cargo.lock must record its own package's manifest version so `--locked`
# publishes don't fail at release time. See docs/versioning.md. Pure
# Python 3; no toolchain needed. The unittest run covers the guard itself.
version-sync:
	python3 -m unittest discover -s scripts -q
	python3 scripts/check_version_sync.py

# Benchmark merge-gate guard. The CI bench gate decides which metrics can
# block a merge; that classification is easy to widen by accident and a
# false positive blocks every PR, so it is unit-tested. Pure Python 3.
bench-gate:
	python3 -m unittest discover -s .github/scripts -q

# Stamp every version file for a release and print the follow-up step.
# PACKAGE selects the scope: crate | node | python (single-package patch,
# stays on the crate's release line), each (every package to its own next
# patch; no VERSION), or all (coordinated minor/major, patch must be 0).
# See docs/versioning.md.
#   make release-prep PACKAGE=node VERSION=0.1.5
#   make release-prep PACKAGE=each
release-prep:
	python3 scripts/release_prep.py --package $(PACKAGE) $(if $(VERSION),--version $(VERSION))

# Doc-surface gate. Every public item on the default (docs.rs) surface must be
# documented, and every intra-doc link must resolve. Uses default features so
# the internal `test-helpers` modules stay out of scope — this is exactly the
# page docs.rs renders. Keeps the reference fully populated and navigable.
doc-check:
	RUSTDOCFLAGS="-D missing_docs -D rustdoc::broken_intra_doc_links -D rustdoc::private_intra_doc_links" cargo doc --no-deps --lib

test:
	cargo test --features test-helpers,graph-index

# Coverage (cargo-llvm-cov; install: cargo install cargo-llvm-cov)
# Function coverage gates at 89, lines/regions at 90. The vector-distance SIMD
# kernels ship per-instruction-set variants (AVX-512 / AVX2 / scalar) chosen at
# runtime via `is_x86_feature_detected!`, so a single CI run executes exactly
# one tier and the *other* tiers' variants are counted as uncovered functions.
# The kernels themselves are exercised (each tier passes when run), but no
# single-CPU run can execute all variants: even merging AVX-512 + AVX2 + scalar
# profdata tops out at ~89.7% functions. Lines/regions weight by executed code
# rather than variant count, so they stay at 90. Revisit if the coverage job
# moves to an AVX-512 runner with a multi-tier profdata merge.
COVERAGE_FEATURES := test-helpers,graph-index
COVERAGE_GATE := --fail-under-lines 90 --fail-under-functions 89 --fail-under-regions 90 --ignore-filename-regex "test_helpers/"

coverage:                      # CI gate: ≥90% lines/regions, ≥89% functions + lcov.info for codecov upload
	cargo llvm-cov --summary-only --features $(COVERAGE_FEATURES) $(COVERAGE_GATE)

coverage-ci:                    # the CI gate via nextest (same thresholds); needs cargo-nextest installed
	cargo llvm-cov nextest --summary-only --features $(COVERAGE_FEATURES) $(COVERAGE_GATE)

# The `coverage-ci` gate split across machines: the same features, test set,
# thresholds and ignore regex, with the suite run in slices. CI runs it as
#   make coverage-archive                                  # once: build
#   make coverage-shard COVERAGE_SHARD=i COVERAGE_SHARDS=n # per slice, i = 1..n
#   make coverage-report                                   # once all slices ran
# `coverage-archive` builds the instrumented tests once into a nextest
# archive. Each `coverage-shard` runs every n-th test of it (`slice:`
# partitions across all test binaries, so slices stay even although most
# binaries hold a handful of tests) and folds that slice's raw profiles into
# one indexed profile. `coverage-report` merges every slice's profile into the
# profile `cargo llvm-cov report` reads, unpacks the archive's binaries where
# the report looks for them, and applies the thresholds to the whole suite.
# The archive and the profiles directory are what the CI jobs hand between
# machines; run all three locally to reproduce the gate end to end.
COVERAGE_ARCHIVE ?= target/coverage-tests.tar.zst
COVERAGE_PROFILES ?= target/coverage-profiles
COVERAGE_SHARD ?= 1
COVERAGE_SHARDS ?= 1
# Where `cargo llvm-cov` builds, writes raw profiles and reads the merged one.
LLVM_COV_TARGET = $(or $(CARGO_TARGET_DIR),target)/llvm-cov-target
# The llvm-profdata `cargo llvm-cov` itself uses: the toolchain's llvm-tools.
LLVM_PROFDATA = $(shell rustc --print sysroot)/lib/rustlib/$(shell rustc -vV | sed -n 's|host: ||p')/bin/llvm-profdata

coverage-archive:
	cargo llvm-cov nextest-archive --features $(COVERAGE_FEATURES) --archive-file $(COVERAGE_ARCHIVE)

coverage-shard:
	cargo llvm-cov clean --profraw-only
	# nextest extracts the archive here, and needs the directory to exist.
	mkdir -p $(LLVM_COV_TARGET)
	cargo llvm-cov nextest --no-report --archive-file $(COVERAGE_ARCHIVE) --extract-overwrite --partition slice:$(COVERAGE_SHARD)/$(COVERAGE_SHARDS)
	mkdir -p $(COVERAGE_PROFILES)
	find $(LLVM_COV_TARGET) -maxdepth 1 -name '*.profraw' > $(LLVM_COV_TARGET)/shard-profraw-list
	$(LLVM_PROFDATA) merge -sparse -f $(LLVM_COV_TARGET)/shard-profraw-list -o $(COVERAGE_PROFILES)/shard-$(COVERAGE_SHARD)-of-$(COVERAGE_SHARDS).profdata
	cargo llvm-cov clean --profraw-only

# `coverage-report` is `coverage-unpack` then `coverage-gate`; CI runs the two
# apart, unpacking while the slices still run.
coverage-report:
	$(MAKE) coverage-unpack
	$(MAKE) coverage-gate

# Unpacks the archive's binaries where `cargo llvm-cov report` looks for them.
coverage-unpack:
	cargo llvm-cov clean --profraw-only
	rm -rf $(LLVM_COV_TARGET)/target
	mkdir -p $(LLVM_COV_TARGET)
	zstd -dc $(COVERAGE_ARCHIVE) | tar -xf - -C $(LLVM_COV_TARGET)

# Merges every slice's profile and applies the thresholds. Refuses unless the
# profiles directory holds exactly slices 1..n of one n: a missing slice would
# gate on part of the suite.
coverage-gate:
	@n=$$(ls $(COVERAGE_PROFILES) | sed -n 's/^shard-[0-9][0-9]*-of-\([0-9][0-9]*\)\.profdata$$/\1/p' | sort -u); \
	[ "$$(echo $$n | wc -w)" -eq 1 ] || { echo "coverage-gate: want the slices of one shard count in $(COVERAGE_PROFILES), found: $$(echo $$n)"; exit 1; }; \
	[ "$$(ls $(COVERAGE_PROFILES) | wc -l)" -eq "$$n" ] || { echo "coverage-gate: want exactly $$n files in $(COVERAGE_PROFILES)"; ls $(COVERAGE_PROFILES); exit 1; }; \
	for i in $$(seq 1 $$n); do \
	  [ -f $(COVERAGE_PROFILES)/shard-$$i-of-$$n.profdata ] || { echo "coverage-gate: slice $$i of $$n missing"; exit 1; }; \
	done; \
	echo "coverage-gate: merging slices 1..$$n"
	cargo llvm-cov clean --profraw-only
	$(LLVM_PROFDATA) merge -sparse $(COVERAGE_PROFILES)/*.profdata -o $(LLVM_COV_TARGET)/$(notdir $(CURDIR)).profdata
	cargo llvm-cov report --nextest-archive-file $(COVERAGE_ARCHIVE) --summary-only $(COVERAGE_GATE)

coverage-summary:              # quick terminal summary
	cargo llvm-cov --summary-only --features test-helpers,graph-index

# Note: an earlier `coverage-arena` gate was retired when the
# custom MemoryArena it covered was deleted. The remaining
# `unsafe` surface in the FTS stack is one bumpalo lifetime
# extension in `FtsBuilder::add_doc` plus small pockets in
# `format/` byte parsing — covered by the regular `coverage`
# gate plus the `miri` and `asan` lanes below.

# Benchmarks
bench:
	cargo bench --features test-helpers,graph-index

bench-quick:
	INFINO_BENCH_SUPERFILE_DOCS=100000 cargo bench --features test-helpers,graph-index -- superfile fts warm

# Memory safety oracles for the FTS / format `unsafe` surface.
# The remaining `unsafe` surface is one bumpalo lifetime
# extension in `FtsBuilder::add_doc` plus byte parsing inside
# `format/`. We run miri + asan to validate both.

# miri: Rust's MIR interpreter. Catches LANGUAGE-level UB — bugs that are wrong
#   by Rust's rules even if they happen to work on this hardware. Specifically:
#     * Stacked/Tree Borrows aliasing violations (pointer aliasing model)
#     * Pointer provenance bugs (int-to-ptr round-trips losing metadata)
#     * Reads of uninitialized memory
#     * Misaligned reads/writes (UB on ARM even if they work on x86)
#     * Data races
#   Cost: 100-1000× slower than native; --lib filter keeps it manageable.
#   Install once: `rustup +nightly component add miri`
miri:
	# --lib skips integration-test crates so we don't pay miri's
	# compile-the-world tax on dev-deps. Targets the FTS surface
	# (builder + reader byte handling, format parsing).
	cargo +nightly miri test --lib superfile::fts

# asan: LLVM AddressSanitizer. Catches HARDWARE-level memory errors at execution
#   time — instrumented allocator + shadow memory. Specifically:
#     * Use-after-free
#     * Heap buffer overflow/underflow
#     * Stack buffer overflow / use-after-return / use-after-scope
#     * Memory leaks (LSan bundled in)
#   Cost: 2-3× native; usable on wider surfaces than miri.
#
# Why the cryptic --target flag: sanitizers must be applied at the TARGET level,
#   not host. Without an explicit --target, cargo skips recompiling std with the
#   sanitizer and ASAN misses bugs in std-allocated buffers (which is most of
#   them). The `rustc -vV | sed ...` extracts the host triple (e.g.
#   aarch64-apple-darwin) and forces cargo to rebuild std under instrumentation.
#
# miri vs asan are complementary, not redundant — miri catches Rust-rule
#   violations the CPU is fine with; asan catches real-hardware memory errors
#   miri can't simulate (FFI, real-allocator behavior). Run both.
asan:
	RUSTFLAGS="-Z sanitizer=address" \
	cargo +nightly test --lib \
	  --target $$(rustc -vV | sed -n 's|host: ||p') superfile::fts

# kani: bounded model checking. For every input inside each proof's bounds
#   (every byte value, width, offset and length up to a limit), proves the
#   code returns what its reference returns and never panics, overflows or
#   indexes out of bounds. A test samples inputs; a proof covers them all.
#   Proofs live in `#[cfg(kani)]` modules and never reach a normal build.
#   --no-default-features leaves out mimalloc, a C allocator Kani can't model.
#   Install once (the version CI pins):
#   `cargo install --locked kani-verifier --version 0.68.0 && cargo kani setup`
#   KANI_ARGS picks proofs or parallelism, e.g.
#   `make kani KANI_ARGS="--harness superfile::bits::proofs::w63::"`. A full
#   run is hours of CPU and one proof needs up to ~13 GB, so size --jobs to
#   memory (needs `--output-format terse`).
KANI_ARGS ?=
kani:
	cargo kani --lib --no-default-features $(KANI_ARGS)

# Doctests — runs the README quick example (the crate doc via
# `include_str!`) and any rustdoc examples. No `test-helpers`, so it
# exercises the same curated public API a downstream user sees.
doctest:
	cargo test --doc

# Remote-transport lane. The `remote` feature is off in the default gates
# (it is off in the shipped library and excluded from the coverage %), so its
# tests never run above — run them explicitly here or the transport bit-rots.
# The wire codec's unit tests plus the hermetic HTTP round-trip tests.
test-remote:
	cargo test --features remote --lib catalog::remote::wire
	cargo test --features remote --test remote

# Tracing lane. `detailed-tracing` is off in the default gates, which only
# compile it, so the spans a search exports and the span on a whole-object
# storage read are tested here. Its wrappers deepen every call's stack, so
# the sync calls are checked against the stack budget here as well.
test-tracing:
	cargo test --features test-helpers,graph-index,metering,detailed-tracing --test search_spans
	cargo test --features test-helpers,graph-index,metering,detailed-tracing --test sync_calls_on_a_worker_stack
	cargo test --features test-helpers,graph-index,metering,detailed-tracing --lib storage::local_fs::tests::get_span::

# Feature-off lane. The shipped library has no `graph-index`, and every
# test lane above turns it on, so the build a user gets only got linted.
# This runs the library's unit tests without it: the strided graph alone,
# a resident index of a kind the build does not know, no walks.
test-no-graph:
	cargo test --features test-helpers --lib

# `test-no-graph` in two halves, for two CI runners. Part 1 runs the tests
# under the modules in NO_GRAPH_PART_1 (libtest filters match substrings of
# the test path); part 2 runs the same command with each of them as a
# `--skip`, so the two parts run every test exactly once between them. The
# list splits the suite's run time roughly in half.
NO_GRAPH_PART_1 := supertable::query:: supertable::opann:: supertable::optimize:: supertable::handle::
test-no-graph-1:
	cargo test --features test-helpers --lib -- $(NO_GRAPH_PART_1)

test-no-graph-2:
	cargo test --features test-helpers --lib -- $(addprefix --skip ,$(NO_GRAPH_PART_1))

# Build the API docs locally, exactly as docs.rs renders them: crate only
# (`--no-deps`), default features, opened in a browser. The landing page is
# the README (lib.rs pulls it in via `include_str!`); the rest is rustdoc
# from the public items' doc comments. Output: target/doc/infino/index.html.
doc:
	cargo doc --no-deps --open

# Python bindings (PyO3 + maturin). Built standalone — `infino-python` is
# excluded from the cargo workspace, so the core crate never needs a
# Python toolchain. These targets are self-contained: they create a
# throwaway venv under `infino-python/.venv` with the build + test deps.

# Build the extension into the venv and run the smoke tests.
python-test:
	python3 -m venv infino-python/.venv
	infino-python/.venv/bin/pip install -q --upgrade pip
	infino-python/.venv/bin/pip install -q maturin pytest pyarrow pandas duckdb
	VIRTUAL_ENV=$(CURDIR)/infino-python/.venv infino-python/.venv/bin/maturin develop --locked -m infino-python/Cargo.toml
	infino-python/.venv/bin/python -m pytest infino-python/tests/ -v

# Type-check the package and a sample consumer under `mypy --strict`,
# against the source stubs (no extension build needed). Checking
# `__init__.py` verifies its re-exports match the `_infino` stub; checking
# the sample fails the run if the surface drifts or a `Literal` argument
# widens to plain `str`.
python-typecheck:
	python3 -m venv infino-python/.venv
	infino-python/.venv/bin/pip install -q --upgrade pip mypy
	MYPYPATH=infino-python/python infino-python/.venv/bin/mypy \
		--config-file infino-python/pyproject.toml \
		infino-python/python/infino/__init__.py \
		infino-python/tests/typing/quickstart.py

# Build a release abi3 wheel for the current platform into
# `infino-python/dist/` (one wheel covers CPython >= 3.9).
python-wheel:
	python3 -m venv infino-python/.venv
	infino-python/.venv/bin/pip install -q --upgrade pip maturin
	infino-python/.venv/bin/maturin build --release --locked --out infino-python/dist -m infino-python/Cargo.toml

# Concurrent example notebooks; lower it on smaller runners.
CONCURRENT_EXAMPLE_TESTS ?= 4

# Build the bindings from source and execute every example notebook (a failing
# cell fails the target). Notebooks run in parallel — each uses a distinct
# scratch dir. The venv is a reused throwaway (gitignored).
python-examples-test:
	python3 -m venv infino-python/.venv
	infino-python/.venv/bin/pip install -q --upgrade pip maturin
	VIRTUAL_ENV=$(CURDIR)/infino-python/.venv infino-python/.venv/bin/maturin develop --locked -m infino-python/Cargo.toml
	# Drop infino from the requirements; the from-source build above is what runs.
	grep -v '^[[:space:]]*infino' infino-python/examples/requirements.txt \
		| infino-python/.venv/bin/pip install -q -r /dev/stdin
	# The langchain examples add the langchain-infino integration and its stack.
	# Strip every infino line (incl. langchain-infino) so pip never pulls infino
	# from PyPI over the from-source build; install langchain-infino with --no-deps
	# so it links against the build above instead of dragging in its own infino.
	grep -v 'infino' infino-python/examples/langchain/requirements.txt \
		| infino-python/.venv/bin/pip install -q -r /dev/stdin
	infino-python/.venv/bin/pip install -q --no-deps langchain-infino
	infino-python/.venv/bin/pip install -q nbconvert ipykernel
	# Warm the shared embedding model so parallel workers don't race the download.
	PYTHONPATH=infino-python/examples infino-python/.venv/bin/python \
		-c "from _shared.embedding import _get_model; _get_model()" >/dev/null
	# Run the example notebooks. The langchain/ suite goes through the published
	# integration package; a breaking infino API change can land before that
	# package ships a compatible release, so it is gated on a compat probe and
	# skipped (with a note) rather than hard-failing when it isn't ready yet.
	# Direct-infino examples always run; LLM notebooks degrade to a note w/o a key.
	# Kernels talk over Unix sockets in a per-notebook temp dir, not TCP: over
	# TCP, jupyter_client picks a free port and releases it before the kernel
	# binds it, so concurrent kernels can grab the same port and one fails with
	# "Address already in use".
	@PYTHONPATH=infino-python/examples infino-python/.venv/bin/python \
		infino-python/examples/_shared/select_example_notebooks.py | \
	PY=infino-python/.venv/bin/python xargs -P $(CONCURRENT_EXAMPLE_TESTS) -I {} \
		sh -c 'echo "executing {}"; d=$$(mktemp -d); "$$PY" -m nbconvert --to notebook --execute \
			--stdout --ExecutePreprocessor.timeout=900 \
			--KernelManager.transport=ipc --KernelManager.ip="$$d/kernel" "{}" >/dev/null; \
			rc=$$?; rm -rf "$$d"; exit $$rc'; \
	status=$$?; \
	rm -rf infino-python/examples/*/*_data infino-python/examples/_shared/__pycache__; \
	exit $$status

# Node bindings (napi-rs). Built standalone — `infino-node` is excluded
# from the cargo workspace, so the core crate never needs a Node
# toolchain. These targets require npm + a Rust toolchain on PATH.

# Build the addon (debug) + run the node:test smoke suite.
node-test:
	cd infino-node && npm install && npm run build:debug && npm test

# Build a release addon for the current platform.
node-build:
	cd infino-node && npm install && npm run build

# Run the Node examples as end-to-end smoke tests. Assumes the addon is already
# built (run `make node-test` or `make node-build` first); each example's
# `file:../..` dependency links that build. The hybrid-search-api example runs
# with SMOKE=1 so it self-checks and exits instead of serving forever.
node-example:
	cd infino-node/examples/agent-memory && npm install && node index.mjs
	cd infino-node/examples/hybrid-search-api && npm install && SMOKE=1 node index.mjs

# Verify the published package shape: pack the thin main package + the
# host platform package, install them into a throwaway project, and run a
# roundtrip. Reuses an existing build (REBUILD=1 forces a fresh one).
node-verify:
	cd infino-node && ./scripts/verify-pack.sh

# Local "pre-PR" check — same gates CI runs
ci: check doctest coverage test-remote test-tracing test-no-graph
	@echo "✓ ready to PR"

clean:
	cargo clean
	rm -rf target/llvm-cov
	rm -f lcov.info
