# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY "Test_EvolutionDg")

set(LIBRARY_SOURCES
  Actions/Test_ApplyBoundaryCorrections.cpp
  Actions/Test_BoundaryConditions.cpp
  Actions/Test_ComputeTimeDerivative.cpp
  Actions/Test_NormalCovectorAndMagnitude.cpp
  Actions/Test_SendAuxiliaryData.cpp
  Initialization/Test_BoundaryEvolvedVariables.cpp
  Initialization/Test_Mortars.cpp
  Initialization/Test_ProjectSpectralFilters.cpp
  Initialization/Test_QuadratureTag.cpp
  Initialization/Test_SetupEqualRateRegions.cpp
  Initialization/Test_SpectralFilters.cpp
  Test_AtomicInboxBoundaryData.cpp
  Test_BackgroundGrVars.cpp
  Test_BlockSupportsSubcell.cpp
  Test_BoundaryCorrectionsHelper.cpp
  Test_BoundaryData.cpp
  Test_BoundaryEvolvedVariables.cpp
  Test_CleanMortarHistory.cpp
  Test_InboxTags.cpp
  Test_InterfaceDataPolicy.cpp
  Test_InterpolatedBoundaryData.cpp
  Test_MortarData.cpp
  Test_MortarDataHolder.cpp
  Test_MortarInfo.cpp
  Test_MortarTags.cpp
  Test_NormalVectorTags.cpp
  Test_NumberOfSubcellPoints.cpp
  Test_OnlyDgBlockIds.cpp
  Test_SubcellElementDistribution.cpp
  Test_TimeInterpolateMortarData.cpp
  Test_UsingSubcell.cpp
  )

add_subdirectory(EqualRateLts)
add_subdirectory(Limiters)
add_subdirectory(Messages)

add_test_library(${LIBRARY} "${LIBRARY_SOURCES}")

target_link_libraries(
  ${LIBRARY}
  PRIVATE
  Amr
  Boost::boost
  CoordinateMaps
  DataStructures
  DataStructuresHelpers
  DiscontinuousGalerkin
  Domain
  DomainCreators
  DomainStructure
  DomainTimeDependence
  Evolution
  EvolutionDgActionsHelpers
  GeneralRelativitySolutions
  Hydro
  LinearOperators
  Options
  RelativisticEulerSolutions
  Spectral
  Time
  Utilities
  )
