# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY ElementPatches)

add_spectre_library(${LIBRARY})

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  PatchElementArray.hpp
  PatchTable.hpp
  )

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  PatchTable.cpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  DataStructures
  DomainStructure
  ErrorHandling
  Parallel
  Spectral
  Utilities

  PRIVATE
  Domain
  )
