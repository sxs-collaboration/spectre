# Distributed under the MIT License.
# See LICENSE.txt for details.

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  AtomicInboxBoundaryData.hpp
  BackgroundGrVars.hpp
  BlockSupportsSubcell.hpp
  BoundaryData.hpp
  BoundaryEvolvedVariables.hpp
  CleanMortarHistory.hpp
  DgElementArray.hpp
  InboxBoundaryData.hpp
  InboxTags.hpp
  InterfaceDataPolicy.hpp
  InterpolatedBoundaryData.hpp
  MortarData.hpp
  MortarDataHolder.hpp
  MortarInfo.hpp
  MortarTags.hpp
  NormalVectorTags.hpp
  NumberOfSubcellPoints.hpp
  OnlyDgBlockIds.hpp
  OptionTags.hpp
  SubcellElementDistribution.hpp
  TimeDerivativeDecisions.hpp
  TimeInterpolateMortarData.hpp
  UsingSubcell.hpp
  )

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  AtomicInboxBoundaryData.cpp
  BoundaryData.cpp
  CleanMortarHistory.cpp
  InboxBoundaryData.cpp
  InboxTags.cpp
  InstantiateBoundaryHistory.cpp
  InterfaceDataPolicy.cpp
  InterpolatedBoundaryData.cpp
  MortarData.cpp
  MortarDataHolder.cpp
  MortarInfo.cpp
  NumberOfSubcellPoints.cpp
  OnlyDgBlockIds.cpp
  SubcellElementDistribution.cpp
  TimeInterpolateMortarData.cpp
  )

add_subdirectory(Actions)
add_subdirectory(EqualRateLts)
add_subdirectory(Initialization)
add_subdirectory(Limiters)
add_subdirectory(Messages)
