# Embedded Host Profile

Date: 2026-07-10

Status: host profile covered

Contract: [`../contracts/embedded-profile-contract.md`](../contracts/embedded-profile-contract.md)

## Purpose

This profile protects generic header-only runtime properties that are useful
across embedded and realtime deployments. It is not a target certification
framework.

## Library-Only Build

The profile does not create executable targets unless tests are explicitly
enabled:

```bash
cmake -S . -B build-embedded-lib \
  -DMINISOLVER_EMBEDDED_PROFILE=ON \
  -DMINISOLVER_BUILD_TESTS=OFF
cmake --build build-embedded-lib
```

## Qualification Build

```bash
cmake -S . -B build-embedded \
  -DCMAKE_BUILD_TYPE=Release \
  -DMINISOLVER_EMBEDDED_PROFILE=ON \
  -DMINISOLVER_BUILD_TESTS=ON \
  -DMINISOLVER_BUILD_EXAMPLES=OFF \
  -DMINISOLVER_BUILD_TOOLS=OFF \
  -DMINISOLVER_FETCH_DEPS=OFF
cmake --build build-embedded -j16
ctest --test-dir build-embedded --output-on-failure
```

The four tests cover:

1. generated-model solve and solve-time zero allocation;
2. invalid horizon fail-fast;
3. invalid config fail-fast;
4. incompatible model/integrator family fail-fast.

The smoke target uses MiniMatrix, poison stream headers, `-Werror`,
`-fno-exceptions`, and `-fno-rtti`.

## Claim Boundary

The checked claim is limited to the tested host compiler and generated model:

- constrained headers compile without exceptions, RTTI, or streams;
- logging/profiling compile out;
- `solve()` performs no measured heap allocations after setup;
- invalid setup is rejected directly;
- valid numerical failures remain visible through solver status.

Compiler-specific binary size, complete stack bounds, RTOS behavior, and WCET
belong to a future target project. Do not add generic gates for them before a
real target and budget are selected.
