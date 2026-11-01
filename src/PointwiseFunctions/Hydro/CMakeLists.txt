# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY Hydro)

add_spectre_library(${LIBRARY})

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  ComovingMagneticField.cpp
  InversePlasmaBeta.cpp
  LorentzFactor.cpp
  LowerSpatialFourVelocity.cpp
  MagneticFieldTreatment.cpp
  MassFlux.cpp
  MassWeightedFluidItems.cpp
  QuadraticCurvatureScalars.cpp
  QuadrupoleFormula.cpp
  Ricci.cpp
  SoundSpeedSquared.cpp
  SpecificEnthalpy.cpp
  SpecificEntropy.cpp
  StressEnergy.cpp
  TransportVelocity.cpp
  WeylElectric.cpp
  )

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  ComovingMagneticField.hpp
  InversePlasmaBeta.hpp
  LorentzFactor.hpp
  LowerSpatialFourVelocity.hpp
  MagneticFieldTreatment.hpp
  MassFlux.hpp
  MassWeightedFluidItems.hpp
  PrimitiveSources.hpp
  QuadraticCurvatureScalars.hpp
  QuadrupoleFormula.hpp
  Ricci.hpp
  SoundSpeedSquared.hpp
  SpecificEnthalpy.hpp
  SpecificEntropy.hpp
  StressEnergy.hpp
  Tags.hpp
  TagsDeclarations.hpp
  Temperature.hpp
  TransportVelocity.hpp
  Units.hpp
  WeylElectric.hpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  Boost::boost
  DataStructures
  ErrorHandling
  H5
  GeneralRelativity
  Options
  Serialization
  INTERFACE
  )

add_subdirectory(EquationsOfState)
add_subdirectory(InitialData)
add_subdirectory(Python)
