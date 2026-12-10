# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY "Test_TypeTraits")

set(LIBRARY_SOURCES
  Test_ArraySize.cpp
  Test_CreateGetStaticMemberVariableOrDefault.cpp
  Test_CreateGetTypeAliasOrDefault.cpp
  Test_CreateHasStaticMemberVariable.cpp
  Test_CreateHasTypeAlias.cpp
  Test_CreateIsCallable.cpp
  Test_FastPointerCast.cpp
  Test_FunctionInfo.cpp
  Test_GetFundamentalType.cpp
  Test_HasEquivalence.cpp
  Test_HasInequivalence.cpp
  Test_IsA.cpp
  Test_IsCallable.cpp
  Test_IsComplexOfFundamental.cpp
  Test_IsDeviceCapable.cpp
  Test_IsInteger.cpp
  Test_IsIterable.cpp
  Test_IsMaplike.cpp
  Test_IsStdArrayOfSize.cpp
  Test_IsStreamable.cpp
  )

add_test_library(${LIBRARY} "${LIBRARY_SOURCES}")

target_link_libraries(
  ${LIBRARY}
  PRIVATE
  DataStructures
  Spectral
  SpectreKokkos
  )
