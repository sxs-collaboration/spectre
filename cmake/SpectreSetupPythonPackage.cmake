# Distributed under the MIT License.
# See LICENSE.txt for details.

if (ENABLE_PYTHON)
  spectre_define_test_timeout_factor_option(PYTHON "Python")

  option(PY_DEV_MODE "Enable development mode for the Python package, meaning \
  that Python files are symlinked rather than copied to the build directory" OFF)
  function(configure_or_symlink_py_file SOURCE_FILE TARGET_FILE)
    if(PY_DEV_MODE)
      get_filename_component(_TARGET_FILE_DIR ${TARGET_FILE} DIRECTORY)
      execute_process(COMMAND
        ${CMAKE_COMMAND} -E make_directory ${_TARGET_FILE_DIR})
      execute_process(COMMAND
        ${CMAKE_COMMAND} -E create_symlink ${SOURCE_FILE} ${TARGET_FILE})
    else()
      configure_file(${SOURCE_FILE} ${TARGET_FILE} @ONLY)
    endif()
  endfunction()

  set(SPECTRE_PYTHON_PREFIX "${SPECTRE_PYTHON_PREFIX_PARENT}/spectre")

  # Create the root __init__.py file
  configure_or_symlink_py_file(
    "${CMAKE_SOURCE_DIR}/support/Python/__init__.py"
    "${SPECTRE_PYTHON_PREFIX}/__init__.py"
  )

  # Create the root __main__.py entry point
  configure_or_symlink_py_file(
    "${CMAKE_SOURCE_DIR}/support/Python/__main__.py"
    "${SPECTRE_PYTHON_PREFIX}/__main__.py"
  )
  # Also link the main entry point to bin/
  set(PYTHON_EXE_COMMAND "-m spectre")
  set(PYTHON_EXEC_ENV_VARS "")
  # At some point we needed to preload jemalloc for the Python bindings to work,
  # otherwise we got "cannot allocate memory in static TLS block" errors when
  # using jemalloc. This is fixed by avoiding to link jemalloc into libraries in
  # the first place (we only dynamically link it into executables). If we want to
  # link jemalloc into libraries again (e.g. to use jemalloc features explicitly
  # in the code), the best way to do this would be to build jemalloc with a prefix
  # and use it as a custom allocator where needed, instead of generically
  # replacing the system allocator.
  #
  # ParaView needs specific environment variables set, e.g. 'LD_LIBRARY_PATH', but
  # they can interfere with simulations, e.g. when they point to ParaView's
  # bundled MPI which may be different to the MPI we built with. Therefore we
  # disable this for now. This means we can't use the pre-built ParaView binaries
  # that bundle their own MPI and Python, unless we find a way to set the needed
  # environment variables only when running ParaView. Everything should work
  # when using a ParaView built with the same MPI and Python as the rest of
  # SpECTRE.
  # if(PARAVIEW_PYTHON_ENV_VARS)
  #   string(APPEND PYTHON_EXEC_ENV_VARS " ${PARAVIEW_PYTHON_ENV_VARS}")
  # endif()
  #
  # HDF5 file locking can be a problem when a simulation is writing data and we
  # try to read it at the same time. We disable file locking by default when
  # writing H5 files in simulations (see H5File.hpp), but readers may still have
  # file locking enabled (e.g. h5py does this by default) and this creates file
  # locks at the system level that prevent the simulation from writing to the
  # file. Therefore we disable file locking here to avoid crashing simulations.
  # Better solutions are described in H5File.hpp.
  string(APPEND PYTHON_EXEC_ENV_VARS " HDF5_USE_FILE_LOCKING=FALSE")
  configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/SpectrePythonExecutable.sh"
    "${CMAKE_BINARY_DIR}/tmp/spectre")
  file(COPY "${CMAKE_BINARY_DIR}/tmp/spectre"
    DESTINATION "${CMAKE_BINARY_DIR}/bin"
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ
      GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)

  configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/SpectrePythonExecutable.sh"
    "${CMAKE_BINARY_DIR}/tmp/spectre")
  file(COPY "${CMAKE_BINARY_DIR}/tmp/spectre"
    DESTINATION "${CMAKE_BINARY_DIR}/bin"
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ
      GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)

  # Also link the Python interpreter to bin/python-spectre as an easy way to jump
  # into a Python shell or run a script that uses pybindings
  set(PYTHON_EXE_COMMAND "")
  configure_file(
    "${CMAKE_SOURCE_DIR}/cmake/SpectrePythonExecutable.sh"
    "${CMAKE_BINARY_DIR}/tmp/python-spectre")
  file(COPY "${CMAKE_BINARY_DIR}/tmp/python-spectre"
    DESTINATION "${CMAKE_BINARY_DIR}/bin"
    FILE_PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ
      GROUP_EXECUTE WORLD_READ WORLD_EXECUTE)

  # Write configuration files for installing the Python modules
  file(STRINGS
    ${CMAKE_SOURCE_DIR}/support/Python/requirements.txt
    SPECTRE_PY_DEPS)
  file(STRINGS
    ${CMAKE_SOURCE_DIR}/support/Python/dev_requirements.txt
    SPECTRE_PY_DEV_DEPS)
  list(FILTER SPECTRE_PY_DEPS EXCLUDE REGEX "^#")
  list(FILTER SPECTRE_PY_DEV_DEPS EXCLUDE REGEX "^#")
  list(REMOVE_ITEM SPECTRE_PY_DEPS "")
  list(REMOVE_ITEM SPECTRE_PY_DEV_DEPS "")
  # The Python package doesn't include SimulationSupport because it is used for
  # running simulations, not needed for reading data and postprocessing.
  list(FILTER SPECTRE_PY_DEPS EXCLUDE REGEX "^SimulationSupport")
  list(JOIN SPECTRE_PY_DEPS "\n    " SPECTRE_PY_DEPS_OUTPUT)
  list(JOIN SPECTRE_PY_DEV_DEPS "\n    " SPECTRE_PY_DEV_DEPS_OUTPUT)
  configure_or_symlink_py_file(
    "${CMAKE_SOURCE_DIR}/pyproject.toml"
    "${SPECTRE_PYTHON_PREFIX_PARENT}/pyproject.toml")
  configure_or_symlink_py_file(
    "${CMAKE_SOURCE_DIR}/setup.cfg"
    "${SPECTRE_PYTHON_PREFIX_PARENT}/setup.cfg")

  # Write a file to be able to set up the new python path.
  file(WRITE
    "${CMAKE_BINARY_DIR}/tmp/LoadPython.sh"
    "#!/bin/sh\n"
    "export PYTHONPATH=${PYTHONPATH}\n"
    )
  configure_file(
    "${CMAKE_BINARY_DIR}/tmp/LoadPython.sh"
    "${CMAKE_BINARY_DIR}/bin/LoadPython.sh")

  # Install the SpECTRE Python package to the CMAKE_INSTALL_PREFIX, using pip.
  # This will install the package into the expected subdirectory, typically
  # `lib/pythonX.Y/site-packages/`. It also creates symlinks to entry points
  # specified in `setup.py`.
  install(
    CODE "execute_process(\
      COMMAND ${Python_EXECUTABLE} -m pip install \
        --no-deps --no-input --no-cache-dir --no-index --ignore-installed \
        --disable-pip-version-check --no-build-isolation \
        --prefix ${CMAKE_INSTALL_PREFIX} ${SPECTRE_PYTHON_PREFIX_PARENT} \
      )"
    )
endif()
add_custom_target(all-pybindings)

# Add a python module, either with or without python bindings and with
# or without additional python files. If bindings are being provided then
# the library will be named Py${MODULE_NAME}, e.g. if MODULE_NAME is
# DataStructures then the library name is PyDataStructures.
#
# - MODULE_NAME   The name of the module, e.g. DataStructures.
#
# - MODULE_PATH   Path inside the module, e.g. submodule0/submodule1 would
#                 result in loading spectre.submodule0.submodule1
#
# - SOURCES       The C++ source files for bindings. Omit if no bindings
#                 are being generated.
#
# - LIBRARY_NAME  The name of the C++ libray, e.g. PyDataStructures.
#                 Required if SOURCES are specified. Must begin with "Py".
#
# - PYTHON_FILES  List of the python files (relative to
#                 ${CMAKE_SOURCE_DIR}/src) to add to the module. Omit if
#                 no python files are to be provided.
function(SPECTRE_PYTHON_ADD_MODULE MODULE_NAME)
  if (NOT ENABLE_PYTHON)
    return()
  endif()
  set(SINGLE_VALUE_ARGS MODULE_PATH LIBRARY_NAME)
  set(MULTI_VALUE_ARGS SOURCES PYTHON_FILES)
  cmake_parse_arguments(
    ARG ""
    "${SINGLE_VALUE_ARGS}"
    "${MULTI_VALUE_ARGS}"
    ${ARGN})

  set(MODULE_LOCATION
    "${SPECTRE_PYTHON_PREFIX}/${ARG_MODULE_PATH}/${MODULE_NAME}")
  get_filename_component(MODULE_LOCATION ${MODULE_LOCATION} ABSOLUTE)

  # Add our python library, if it has sources
  if(BUILD_PYTHON_BINDINGS AND NOT "${ARG_SOURCES}" STREQUAL "")
    if("${ARG_LIBRARY_NAME}" STREQUAL "")
      message(FATAL_ERROR "Set a LIBRARY_NAME for Python module "
          "'${MODULE_NAME}' that has sources.")
    endif()
    if(NOT "${ARG_LIBRARY_NAME}" MATCHES "^Py")
      message(FATAL_ERROR "The LIBRARY_NAME for Python module "
          "'${MODULE_NAME}' must begin with 'Py' but is '${ARG_LIBRARY_NAME}'.")
    endif()

    Python_add_library(${ARG_LIBRARY_NAME} MODULE ${ARG_SOURCES})
    set_target_properties(
      ${ARG_LIBRARY_NAME}
      PROPERTIES
      # These can be turned on once we support them
      INTERPROCEDURAL_OPTIMIZATION OFF
      CXX__VISIBILITY_PRESET OFF
      VISIBLITY_INLINES_HIDDEN OFF
      )

    if (TARGET SpectrePch)
      target_precompile_headers(${ARG_LIBRARY_NAME} REUSE_FROM SpectrePch)
      target_link_libraries(${ARG_LIBRARY_NAME} PRIVATE SpectrePchFlags)
    endif()

    # In order to avoid runtime errors about missing compatibility functions
    # defined in the PythonBindings library, we need to link in the whole
    # archive. This is not needed on macOS.
    if (APPLE)
      target_link_libraries(
        ${ARG_LIBRARY_NAME}
        PUBLIC PythonBindings
        )
    else()
      target_link_libraries(
        ${ARG_LIBRARY_NAME}
        PUBLIC
        -Wl,--whole-archive
        PythonBindings
        -Wl,--no-whole-archive
        )
    endif()
    target_link_libraries(
      ${ARG_LIBRARY_NAME}
      PRIVATE
      CharmModuleInit
      SpectreFlags
      )
    # We don't want the 'lib' prefix for python modules, so we set the output
    # name
    set_target_properties(
      ${ARG_LIBRARY_NAME}
      PROPERTIES
      PREFIX ""
      LIBRARY_OUTPUT_NAME "_Pybindings"
      LIBRARY_OUTPUT_DIRECTORY ${MODULE_LOCATION}
      )
    # We need --no-as-needed since each python module needs to depend on all the
    # shared libraries in order to run successfully.
    set(PY_LIB_LINK_FLAGS "${CMAKE_CXX_LINK_FLAGS}")
    if(NOT APPLE)
      set(PY_LIB_LINK_FLAGS
        "${CMAKE_CXX_LINK_FLAGS} -Wl,--no-as-needed")
    endif()
    set_target_properties(
      ${ARG_LIBRARY_NAME}
      PROPERTIES
      LINK_FLAGS "${PY_LIB_LINK_FLAGS}"
      )
    if(BUILD_TESTING)
      add_dependencies(test-executables ${ARG_LIBRARY_NAME})
    endif()
    add_dependencies(all-pybindings ${ARG_LIBRARY_NAME})
  endif(BUILD_PYTHON_BINDINGS AND NOT "${ARG_SOURCES}" STREQUAL "")

  # configure the Python source files into the build directory
  foreach(PYTHON_FILE ${ARG_PYTHON_FILES})
    # Configure file
    get_filename_component(PYTHON_FILE_JUST_NAME
      "${CMAKE_CURRENT_SOURCE_DIR}/${PYTHON_FILE}" NAME)
    configure_or_symlink_py_file(
      "${CMAKE_CURRENT_SOURCE_DIR}/${PYTHON_FILE}"
      "${MODULE_LOCATION}/${PYTHON_FILE_JUST_NAME}"
      )
  endforeach(PYTHON_FILE ${ARG_PYTHON_FILES})

  # Create empty __init__.py files if none exist
  # We walk up the tree until we get to ${SPECTRE_PYTHON_PREFIX}
  set(CURRENT_MODULE ${MODULE_LOCATION})
  while(NOT ${CURRENT_MODULE} STREQUAL ${SPECTRE_PYTHON_PREFIX})
    set(INIT_FILE_LOCATION "${CURRENT_MODULE}/__init__.py")
    if(NOT EXISTS ${INIT_FILE_LOCATION})
      file(WRITE ${INIT_FILE_LOCATION} "")
    endif()
    get_filename_component(CURRENT_MODULE "${CURRENT_MODULE}/.." ABSOLUTE)
  endwhile()
endfunction()

# Add headers if Python bindings are being built
function (spectre_python_headers LIBRARY_NAME)
  if(NOT BUILD_PYTHON_BINDINGS)
    return()
  endif()
spectre_target_headers(
    ${LIBRARY_NAME}
    # Forward all remaining arguments
    ${ARGN}
    )
endfunction()

# Link with the LIBRARIES if Python bindings are being built
function (spectre_python_link_libraries LIBRARY_NAME)
  if(NOT BUILD_PYTHON_BINDINGS)
    return()
  endif()
  target_link_libraries(
    ${LIBRARY_NAME}
    # Forward all remaining arguments
    ${ARGN}
    )
endfunction()

# Add the DEPENDENCIES if Python bindings are being built
function (spectre_python_add_dependencies LIBRARY_NAME)
  if(NOT BUILD_PYTHON_BINDINGS)
    return()
  endif()
  add_dependencies(
    ${LIBRARY_NAME}
    # Forward all remaining arguments
    ${ARGN}
    )
endfunction()

# Register a python test file with ctest.
# - TEST_NAME    The name of the test,
#                e.g. "Unit.DataStructures.Python.DataVector"
#
# - FILE         The file to add, e.g. Test_DataVector.py
#
# - TAGS         A semicolon separated list of labels for the test,
#                e.g. "Unit;DataStructures;Python"
# - PY_MODULE_DEPENDENCY
#                The python module that this test depends on
#                Set to None if there is no python module dependency
#
# Optionally:
# - TIMEOUT secs Set the test timeout (default 2)
function(SPECTRE_ADD_PYTHON_TEST TEST_NAME FILE TAGS
    PY_MODULE_DEPENDENCY)
  cmake_parse_arguments(ARG "" TIMEOUT "" ${ARGN})
  if(DEFINED ARG_TIMEOUT)
    set(TIMEOUT ${ARG_TIMEOUT})
  else()
    set(TIMEOUT 2)
  endif()
  get_filename_component(FILE "${FILE}" ABSOLUTE)
  string(TOLOWER "${TAGS}" TAGS)

  add_test(
    NAME "${TEST_NAME}"
    COMMAND
    ${Python_EXECUTABLE}
    ${FILE}
    )

  spectre_test_timeout(TIMEOUT PYTHON ${TIMEOUT})

  set(_PY_TEST_ENV_VARS "PYTHONPATH=${PYTHONPATH};OMP_NUM_THREADS=1")

  # The fail regular expression is what Python.unittest returns when no
  # tests are found to be run. We treat this as a test failure.
  set_tests_properties(
    "${TEST_NAME}"
    PROPERTIES
    FAIL_REGULAR_EXPRESSION "Ran 0 test"
    TIMEOUT ${TIMEOUT}
    LABELS "${TAGS};Python"
    ENVIRONMENT "${_PY_TEST_ENV_VARS}"
    )
  # check if this is a unit test, and if so add it to the dependencies
  foreach(LABEL ${TAGS})
    string(TOLOWER "${LABEL}" LOWER_LABEL)
    string(TOLOWER "${PY_MODULE_DEPENDENCY}" LOWER_DEP)
    if("${LOWER_LABEL}" STREQUAL "unit"
        AND NOT "${LOWER_DEP}" STREQUAL "none")
      add_dependencies(unit-tests ${PY_MODULE_DEPENDENCY})
    endif()
  endforeach()
endfunction()

# Register a python test file that uses bindings with ctest.
# - TEST_NAME    The name of the test,
#                e.g. "Unit.DataStructures.Python.DataVector"
#
# - FILE         The file to add, e.g. Test_DataVector.py
#
# - TAGS         A semicolon separated list of labels for the test,
#                e.g. "Unit;DataStructures;Python"
# - PY_MODULE_DEPENDENCY
#                The python module that this test depends on
#                Set to None if there is no python module dependency
#
# Optionally:
# - TIMEOUT secs Set the test timeout (default 2)
function(SPECTRE_ADD_PYTHON_BINDINGS_TEST TEST_NAME FILE TAGS
    PY_MODULE_DEPENDENCY)
  if(NOT BUILD_PYTHON_BINDINGS)
    return()
  endif()
  spectre_add_python_test(
    ${TEST_NAME} ${FILE} "${TAGS}" ${PY_MODULE_DEPENDENCY} ${ARGN})
endfunction()

# Add a convenient target name for the pybindings.
add_custom_target(cli)
add_dependencies(cli all-pybindings)
