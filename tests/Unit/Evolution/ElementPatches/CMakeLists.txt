# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY "Test_ElementPatches")

set(LIBRARY_SOURCES
  Test_PatchTable.cpp
  )

add_test_library(${LIBRARY} "${LIBRARY_SOURCES}")

target_link_libraries(
  ${LIBRARY}
  PRIVATE
  DataStructures
  Domain
  DomainStructure
  ElementPatches
  Parallel
  Spectral
  Utilities
  )

set(EXECUTABLE "Test_PatchElementArray")
add_standalone_test(
  "Unit.Evolution.ElementPatches.PatchElementArray"
  EXECUTABLE ${EXECUTABLE}
  INPUT_FILE "Test_PatchElementArray.yaml")
# Where the patches run can only be checked on several processors: on two
# nodes (processes) with MPI, else on four processors of one node
if (CHARM_USE_MPI)
  set(CHARM_ARGS "+n2 +p2")
else()
  set(CHARM_ARGS "+p4")
endif()
set(TEST_NAME "Unit.Evolution.ElementPatches.PatchElementArrayMultipleProcs")
add_test(
  NAME ${TEST_NAME}
  COMMAND
  ${SHELL_EXECUTABLE}
  -c
  "${CMAKE_BINARY_DIR}/bin/charmrun ${CMAKE_BINARY_DIR}/bin/${EXECUTABLE} \
--input-file ${CMAKE_CURRENT_SOURCE_DIR}/Test_PatchElementArray.yaml \
${CHARM_ARGS} 2>&1"
  )
set_standalone_test_properties(${TEST_NAME})
set_tests_properties(
  ${TEST_NAME}
  PROPERTIES
  FAIL_REGULAR_EXPRESSION "ERROR")
target_link_libraries(
  ${EXECUTABLE}
  PRIVATE
  Charmxx::main
  DataStructures
  Domain
  DomainCreators
  DomainStructure
  ElementPatches
  ErrorHandling
  Informer
  Options
  Parallel
  Spectral
  Utilities
  )
