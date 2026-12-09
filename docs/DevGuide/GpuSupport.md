\cond NEVER
Distributed under the MIT License.
See LICENSE.txt for details.
\endcond

# GPU support {#gpu_support}

\tableofcontents

# Overview

\warning GPU support is experimental and this page will be updated as the
implementation matures.

SpECTRE supports GPU acceleration through the [Kokkos](https://github.com/kokkos/kokkos)
library.

## Build configuration

To enable GPU support, set the CMake option `-D SPECTRE_KOKKOS=ON` when
configuring the build. Either point CMake to a Kokkos installation with
`-D Kokkos_ROOT=path/to/kokkos` or set `-D SPECTRE_FETCH_MISSING_DEPS=ON` to
fetch Kokkos automatically and build it as part of SpECTRE. You also have to
select a parallelization backend for Kokkos and possibly more configuration
options like the GPU architecture to build for. Read the
[Kokkos documentation](https://kokkos.org/kokkos-core-wiki/get-started/configuration-guide.html)
for details on how to configure Kokkos. Here's an example for fetching Kokkos
automatically and building it as part of SpECTRE with the CUDA backend:

```sh
cmake -D SPECTRE_KOKKOS=ON \
      -D SPECTRE_FETCH_MISSING_DEPS=ON \
      -D Kokkos_ENABLE_CUDA=ON \
      ...
```

Here's an example for using an existing Kokkos installation:

```sh
cmake -D SPECTRE_KOKKOS=ON \
      -D Kokkos_ROOT=path/to/kokkos/build \
      -D CMAKE_CXX_COMPILER=path/to/kokkos/bin/nvcc_wrapper \
      ...
```

When building Kokkos separately with the CUDA backend, you have to set the
following configuration options:

- `Kokkos_ENABLE_CUDA_CONSTEXPR=ON`
- `Kokkos_ENABLE_CUDA_RELOCATABLE_DEVICE_CODE`

## Writing code for devices

- Annotate functions that should be callable on the device with
  `KOKKOS_FUNCTION` from `Utilities/Kokkos/KokkosMacros.hpp`. The annotation
  does nothing in builds without Kokkos, so no other changes are needed. This
  header only includes the Kokkos macros, so it can be included anywhere.
- Put code that uses Kokkos types, such as `Kokkos::View` or
  `Kokkos::parallel_for`, in a separate file named after its host counterpart
  with a `Kokkos` suffix, e.g. `VariablesKokkos.hpp`, and include
  `Utilities/Kokkos/KokkosCore.hpp` there. Wrap everything after the
  includes in `#ifdef SPECTRE_KOKKOS`, which is defined when building with
  Kokkos. Add Kokkos-only tests to the build only `if(SPECTRE_KOKKOS)`. Avoid
  `#ifdef SPECTRE_KOKKOS` branches within files shared with host code.
- Specify the layout of multi-dimensional views explicitly, e.g.
  `Kokkos::View<double**, Kokkos::LayoutLeft>`. The default layout differs
  between backends, so code that relies on it can work on a GPU but fail on the
  host, or vice versa.
- Don't call `Kokkos::fence()` after launching kernels. Kernels launched on the
  same execution space instance run in order, and copies to the host such as
  `copy_to_host` or `Kokkos::deep_copy` wait for earlier kernels to finish.
  Fence only before host code reads memory written by a kernel without such a
  copy (e.g. a host-accessible view), before measuring time, or to synchronize
  several execution space instances. In the latter case fence only the instance
  that needs it, e.g. `exec.fence()`.
- Test device code by comparing against its host counterpart. The tests run on
  the host backend in CI, which has no GPUs. Name the test files with a
  `Kokkos` suffix as well, e.g. `Test_VariablesKokkos.cpp`. Tag every test case
  that runs Kokkos code with `[Kokkos]`, so `ctest -L kokkos` runs all of them,
  e.g. on a machine with a GPU. This includes test cases in other files that
  also run some of their checks in a Kokkos kernel, e.g. in `Test_Trace.cpp`.
  The `kokkos-tests` target builds these tests, and they run on a GPU on CI (see
  `.cscs-ci/DeviceTests.yml`).
- `ASSERT` and `ERROR` work in device code. On the device the message is
  streamed into a `DeviceMessage` (`Utilities/ErrorHandling/DeviceMessage.hpp`)
  and passed to `Kokkos::abort`. Only the first failing GPU thread prints its
  message. `DeviceMessage` supports strings, characters, integers,
  floating-point numbers, enums and `std::array`s of these, and prints values of
  other types as `<?>`.
