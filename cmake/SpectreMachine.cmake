# Distributed under the MIT License.
# See LICENSE.txt for details.

option(MACHINE "Select a machine that we know how to run on, such as a \
particular supercomputer" OFF)

# Keep `MACHINE` itself false when no machine is selected so that
# `if(MACHINE)` checks elsewhere (e.g. support/Python/CMakeLists.txt) only
# trigger for a real machine. The name reported by the build info is stored
# separately.
if(MACHINE)
  set(SPECTRE_MACHINE_NAME "${MACHINE}")
else()
  set(SPECTRE_MACHINE_NAME "UNKNOWN")
endif()

message(STATUS "Selected machine: ${SPECTRE_MACHINE_NAME}")
