# Distributed under the MIT License.
# See LICENSE.txt for details.

if (NOT SPECTRE_KOKKOS)
  return()
endif()

# Add a library with device code to test linking it into an executable
add_spectre_library(
  TestKernel
  TestKernel.cpp
)
target_link_libraries(TestKernel PUBLIC Kokkos::kokkos)

# Add a test executable that links against the TestKernel library
set(LIBRARY "Test_Kokkos")

set(LIBRARY_SOURCES
  Test_DeviceMessageKokkos.cpp
  Test_Kokkos.cpp
  )

# Only device builds can test that `ASSERT` aborts on the device
# (Kokkos' SYCL abort doesn't terminate the program yet)
if (SPECTRE_DEBUG AND (Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP))
  list(APPEND LIBRARY_SOURCES Test_KokkosAssertOnDevice.cpp)
endif()
# Same for `ERROR`, `ASSERT_DEVICE_CAPABLE` and `alg::sort`, which abort on the
# device also in release builds
if (Kokkos_ENABLE_CUDA OR Kokkos_ENABLE_HIP)
  list(APPEND LIBRARY_SOURCES
    Test_KokkosAssertDeviceCapableOnDevice.cpp
    Test_KokkosErrorOnDevice.cpp
    Test_KokkosSortAbortsOnDevice.cpp
    )
endif()

add_test_library(${LIBRARY} "${LIBRARY_SOURCES}")

target_link_libraries(
  ${LIBRARY}
  PRIVATE
  TestKernel
  SpectreKokkos
  )
