set(VERSION_FILE "${radiance_BINARY_DIR}/src/rt/Version.c")
create_version_file("${VERSION_FILE}")

# Special instructions for rtrace_dc and rtrace_dc_2305:
# To compile rtrace_dc, uncomment only the definition "DAYSIM" below, and rename the resulting rtrace program to rtrace_dc.
# to compile rtrace_dc_2305, uncomment the definitions "DAYSIM" and "DDS" below, and rename the resulting rtrace program to rtrace_dc_2305.
#add_definitions(-DDAYSIM)
#add_definitions(-DDDS)

# NLJ addition: Simplify PTX file names
macro(PTX_SHROTEN ptx_short_names ptx_names)
  foreach(file ${ptx_names})
    #get_filename_component(file_path "${file}" PATH)
    get_filename_component(file_name "${file}" NAME_WE)
    string(REGEX REPLACE "^cuda_compile_ptx_[0-9]*_?generated_" "" file_name "${file_name}")
    #string(REGEX REPLACE "\\.cu\\." "\\." file_name "${new_file}")
    set(new_file "${CMAKE_BINARY_DIR}/lib/${file_name}.ptx")
    add_custom_command(OUTPUT ${new_file} COMMAND ${CMAKE_COMMAND} -E copy "${file}" "${new_file}" DEPENDS "${file}")
    list(APPEND "${ptx_short_names}" "${new_file}")
  endforeach()
endmacro()

# NLJ addition: Set NVCC flag
macro(ENSURE_NVCC_FLAG flag)
  list(FIND CUDA_NVCC_FLAGS ${flag} index)
  if(index EQUAL -1)
    list(APPEND CUDA_NVCC_FLAGS ${flag})
    set(CUDA_NVCC_FLAGS ${CUDA_NVCC_FLAGS} CACHE LIST "Semi-colon delimit multiple arguments." FORCE)
  endif()
endmacro()

# GPU backend selection.
#   OPTIX9: OptiX 7+ API (developed with OptiX SDK 9.0 and CUDA 13.2). Runs on current drivers.
#   OPTIX6: the original OptiX 6 code. NVIDIA removed OptiX 6 support from drivers R590 and later.
#   NONE:   CPU only.
set(ACCELERAD_GPU "OPTIX9" CACHE STRING "GPU backend: OPTIX9, OPTIX6 (legacy, needs driver R580 or older) or NONE")
set_property(CACHE ACCELERAD_GPU PROPERTY STRINGS OPTIX9 OPTIX6 NONE)
if(DEFINED OptiX_USE AND NOT OptiX_USE) # backwards compatibility: -DOptiX_USE=OFF means CPU only
  set(ACCELERAD_GPU "NONE" CACHE STRING "GPU backend: OPTIX9, OPTIX6 (legacy, needs driver R580 or older) or NONE" FORCE)
endif()
if(ACCELERAD_GPU STREQUAL "OPTIX6")
  set(OptiX_USE ON)
elseif(ACCELERAD_GPU STREQUAL "OPTIX9" OR ACCELERAD_GPU STREQUAL "NONE")
  set(OptiX_USE OFF)
else()
  message(FATAL_ERROR "ACCELERAD_GPU must be OPTIX9, OPTIX6 or NONE (got '${ACCELERAD_GPU}')")
endif()
message(STATUS "Accelerad GPU backend: ${ACCELERAD_GPU}")

add_library(radiance
  "${VERSION_FILE}"
  ../common/paths.c
  ../common/platform.h
  ../common/random.h
  ambcomp.c
  ambient.c
  ambio.c
  aniso.c
  ashikhmin.c
  data.c
  daysim.c
  dielectric.c
  fprism.c
  freeobjmem.c
  func.c
  glass.c
  initotypes.c
  m_alias.c
  m_brdf.c
  m_bsdf.c
  m_clip.c
  m_direct.c
  m_mirror.c
  m_mist.c
  mx_data.c
  mx_func.c
  noise3.c
  normal.c
  o_cone.c
  o_face.c
  o_instance.c
  o_mesh.c
  p_data.c
  p_func.c
  pmap.c
  pmapamb.c
  pmapbias.c
  pmapcontrib.c
  pmapdata.c
  pmapdiag.c
  pmapio.c
  pmapmat.c
  pmapopt.c
  pmapparm.c
  pmaprand.c
  pmapray.c
  pmapsrc.c
  pmaptype.c
  pmcontrib2.c
  pmutil.c
  preload.c
  raytrace.c
  renderopts.c
  source.c
  sphere.c
  srcobstr.c
  srcsamp.c
  srcsupp.c
  t_data.c
  t_func.c
  text.c
  virtuals.c
)

if(WIN32)
  set(rayp_SOURCES raypwin.c)
else()
  set(rayp_SOURCES raypcalls.c)
endif()

add_library(raycalls raycalls.c ${rayp_SOURCES} rayfifo.c)

if(ACCELERAD_GPU STREQUAL "NONE")
  add_definitions(-DACCELERAD_NO_OPTIX)
endif()

# OptiX 7+ backend (src/rt/optix9)
if(ACCELERAD_GPU STREQUAL "OPTIX9")
  find_package(CUDAToolkit REQUIRED)
  add_definitions(-DACCELERAD_OX9)
  if(WIN32)
    set(OptiX9_INSTALL_DIR "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.0.0" CACHE PATH "Path to the OptiX 7+ SDK.")
  else()
    set(OptiX9_INSTALL_DIR "$ENV{HOME}/NVIDIA-OptiX-SDK-9.0.0-linux64-x86_64" CACHE PATH "Path to the OptiX 7+ SDK.")
  endif()
  find_path(OptiX9_INCLUDE optix.h PATHS "${OptiX9_INSTALL_DIR}/include" NO_DEFAULT_PATH)
  if(NOT OptiX9_INCLUDE)
    message(FATAL_ERROR "OptiX SDK headers not found in ${OptiX9_INSTALL_DIR}/include; set OptiX9_INSTALL_DIR.")
  endif()
  # PTX is compiled for a virtual architecture and JIT-compiled by OptiX for the actual GPU.
  # PTX rather than OptiX-IR: with the large material and ambient functions
  # kept out of line (__noinline__, which cut the first-run compile from
  # about 7 minutes to about 10 s), OptiX 9.0 fails to link an OptiX-IR
  # module (OPTIX_ERROR_PIPELINE_LINK_ERROR, no details) on driver 610.88,
  # while the same code as PTX links.
  set(ACCELERAD_CUDA_ARCH "sm_75" CACHE STRING "Lowest GPU architecture to support (PTX target).")

  set(OX9_DIR "${CMAKE_CURRENT_SOURCE_DIR}/optix9")
  set(OX9_DEVICE_HEADERS "${OX9_DIR}/ox9_params.h" "${OX9_DIR}/ox9_device.h" "${OX9_DIR}/ox9_radiance.cuh" "${OX9_DIR}/ox9_bsdf.cuh")
  set(OX9_DEVICE_SOURCES
    ox9_rtrace.cu
  )
  set(OX9_IR_FILES)
  foreach(cu ${OX9_DEVICE_SOURCES})
    get_filename_component(ir_name "${cu}" NAME_WE)
    set(ir_file "${CMAKE_BINARY_DIR}/lib/${ir_name}.ptx")
    add_custom_command(OUTPUT "${ir_file}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_BINARY_DIR}/lib"
      COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" -ptx "-arch=${ACCELERAD_CUDA_ARCH}" --use_fast_math -lineinfo
              -ccbin "${CMAKE_CXX_COMPILER}" "-I${OptiX9_INCLUDE}" "-I${OX9_DIR}"
              -o "${ir_file}" "${OX9_DIR}/${cu}"
      DEPENDS "${OX9_DIR}/${cu}" ${OX9_DEVICE_HEADERS}
      COMMENT "Compiling PTX ${ir_name}.ptx"
      VERBATIM
    )
    list(APPEND OX9_IR_FILES "${ir_file}")
  endforeach()
  add_custom_target(accelerad_device ALL DEPENDS ${OX9_IR_FILES})

  set(ACCELERAD_LIBRARY accelerad)
  add_library(${ACCELERAD_LIBRARY} optix9/ox9_context.c optix9/ox9_scene.c optix9/ox9_ambient.c optix9/ox9_util.c
    optix9/ox9_calc.c optix9/ox9_bsdf.c optix9/ox9.h optix9/ox9_params.h optix9/ox9_scene.h optix9/ox9_calc.h optix9/ox9_bsdf.h)
  target_include_directories(${ACCELERAD_LIBRARY} PUBLIC "${OptiX9_INCLUDE}" "${OX9_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
  target_link_libraries(${ACCELERAD_LIBRARY} PUBLIC CUDA::cudart_static)
  if(MSVC)
    # cudart_static pulls in the static CRT; Radiance uses the DLL CRT. Don't mix them.
    target_link_options(${ACCELERAD_LIBRARY} INTERFACE /NODEFAULTLIB:LIBCMT)
  endif()
  if(WIN32)
    target_link_libraries(${ACCELERAD_LIBRARY} PUBLIC advapi32) # optix_stubs.h reads the registry
  else()
    target_link_libraries(${ACCELERAD_LIBRARY} PUBLIC ${CMAKE_DL_LIBS})
  endif()
  add_dependencies(${ACCELERAD_LIBRARY} accelerad_device)

  set(ACCELERAD_rtrace_files optix9/ox9_rtrace.c)
  set(ACCELERAD_rpict_files optix9/ox9_rpict.c)
  set(ACCELERAD_rcontrib_files optix9/ox9_rcontrib.c)
  set(ACCELERAD_rvu_files) # rvu has no OptiX 9 port; it is built CPU-only below
endif()

# Legacy OptiX 6 backend (NLJ addition)
if(OptiX_USE)
  # This enforces a particular version of CMake that we require to process the script files
  # properly.
  cmake_minimum_required(VERSION 2.8.8 FATAL_ERROR)
  
  # As of CMake 2.6 policies were introduced in order to provide a mechanism for
  # adding backwards compatibility one feature at a time.  We will just specify
  # that all policies will use version 2.6 symantics.
  cmake_policy(VERSION 2.6)

  # Turn off the warning that NVCC issues when generating PTX from our CUDA samples.  This
  # is a custom extension to the FindCUDA code distributed by CMake.
  option(CUDA_REMOVE_GLOBAL_MEMORY_SPACE_WARNING "Suppress the \"Advisory: Cannot tell what pointer points to, assuming global memory space\" warning nvcc makes." ON)

  # Find at least a 2.3 version of CUDA.
  find_package(CUDA 2.3 REQUIRED)

  # Suggest a path to the OptiX SDK directory.
  # This line is taken from FindOptiX.cmake,
  # located in C:\ProgramData\NVIDIA Corporation\OptiX SDK 6.5.0\SDK\CMake.
  if(WIN32)
    set(OptiX_INSTALL_DIR "C:/ProgramData/NVIDIA Corporation/OptiX SDK 6.5.0" CACHE PATH "Path to OptiX installed location.")
  else()
    set(OptiX_INSTALL_DIR "~/NVIDIA-OptiX-SDK-6.5.0-linux64" CACHE PATH "Path to OptiX installed location.")
  endif()

  # Add OptiX CMake files to the module path
  set(CMAKE_MODULE_PATH ${CMAKE_MODULE_PATH} ${OptiX_INSTALL_DIR}/SDK/CMake)

  # Search for the OptiX libraries and include files.
  find_package(OptiX REQUIRED)

  # Add OptiX header files
  include_directories(${OptiX_INCLUDE} ${OptiX_INCLUDE}/optixu ${CUDA_INCLUDE_DIRS})

  # These calls will group PTX and CUDA files into their own directories in the Visual
  # Studio projects.
  source_group("PTX Files"  REGULAR_EXPRESSION ".+\\.ptx$")
  source_group("CUDA Files" REGULAR_EXPRESSION ".+\\.cu$")

  # Add some useful default arguments to the nvcc flags.  This is an example of how we use
  # PASSED_FIRST_CONFIGURE.  Once you have configured, this variable is TRUE and following
  # block of code will not be executed leaving you free to edit the values as much as you
  # wish from the GUI or from ccmake.
  if(NOT PASSED_FIRST_CONFIGURE)
    ENSURE_NVCC_FLAG("--use_fast_math")
    ENSURE_NVCC_FLAG("--gpu-architecture sm_30")
    #ENSURE_NVCC_FLAG("-rdc true")
    ENSURE_NVCC_FLAG("-Xptxas -v")
	
    if (CUDA_VERSION VERSION_LESS "3.0")
      ENSURE_NVCC_FLAG("--keep")
    endif()
    if( APPLE )
      # Undef'ing __BLOCKS__ for OSX builds.  This is due to a name clash between OSX 10.6
      # C headers and CUDA headers
      ENSURE_NVCC_FLAG("-U__BLOCKS__")
    endif()
	
    # Now that everything is done, indicate that we have finished configuring at least once.
    # We use this variable to set certain defaults only on the first pass, so that we don't
    # continually set them over and over again.
    set(PASSED_FIRST_CONFIGURE ON CACHE INTERNAL "Already Configured once?")
  endif(NOT PASSED_FIRST_CONFIGURE)
  
  # This passes a preprocessor definition to cl.exe when processing CUDA code.
  if(USING_WINDOWS_CL)
    list(APPEND CUDA_NVCC_FLAGS --compiler-options /D_USE_MATH_DEFINES)
  endif()
  
  # Compile the CUDA files to OBJ format.
  # This is a macro found in FindCUDA.cmake that compiles the listed
  # CUDA files into OBJ files with the prefix "cuda_compile_generated_"
  # in a subdirectory of the directory specified by CUDA_GENERATED_OUTPUT_DIR.
  CUDA_COMPILE(generated_CUDA_files
    cuda_adaptive_seeding.cu
    cuda_kmeans.cu
  )

  # Compile the OptiX CUDA files to PTX format.
  # This is a macro found in FindCUDA.cmake that compiles the listed
  # CUDA files into PTX files with the prefix "cuda_compile_ptx_generated_"
  # in the directory specified by CUDA_GENERATED_OUTPUT_DIR.
  CUDA_COMPILE_PTX(generated_PTX_files_rtrace
    rtrace.cu
    rtrace_cloud_generator.cu
  )
  CUDA_COMPILE_PTX(generated_PTX_files_rpict
    rpict.cu
    rpict_cloud_generator.cu
  )
  CUDA_COMPILE_PTX(generated_PTX_files_rcontrib
    rcontrib.cu
  )
  CUDA_COMPILE_PTX(generated_PTX_files_rvu
    rvu.cu
  )
  CUDA_COMPILE_PTX(generated_PTX_files
    ambient_cloud_generator.cu
    ambient_normal.cu
    ambient_records.cu
    ambient_sample_generator.cu
    background.cu
    hemisphere_generator.cu
    material_intersect.cu
    irradiance_intersect.cu
    triangle_mesh.cu
  )
  CUDA_COMPILE_PTX(generated_PTX_files_callable
    fisheye.cu
    gencumulativesky.cu
    isotropsky.cu
    material_diffuse.cu
    material_glass.cu
    material_light.cu
    material_normal.cu
    perezlum.cu
    point_cloud_normal.cu
    skybright.cu
    source.cu
    utah.cu
    OPTIONS "-rdc true"
  )
  CUDA_COMPILE_PTX(generated_PTX_files_rcontrib_callable
    disk2square.cu
    klems_full.cu
    klems_half.cu
    klems_quarter.cu
    reinhart.cu
    reinhartb.cu
    tregenza.cu
    uniform.cu
    OPTIONS "-rdc true"
  )

  # Remove the prefix "cuda_compile_ptx_generated_" from PTX files.
  PTX_SHROTEN(PTX_files_rtrace "${generated_PTX_files_rtrace}")
  PTX_SHROTEN(PTX_files_rpict "${generated_PTX_files_rpict}")
  PTX_SHROTEN(PTX_files_rcontrib "${generated_PTX_files_rcontrib}")
  PTX_SHROTEN(PTX_files_rvu "${generated_PTX_files_rvu}")
  PTX_SHROTEN(PTX_files "${generated_PTX_files}")
  PTX_SHROTEN(PTX_files_callable "${generated_PTX_files_callable}")
  PTX_SHROTEN(PTX_files_rcontrib_callable "${generated_PTX_files_rcontrib_callable}")

  # Include source wrappers for OptiX and CUDA.
  # The empty blank.cpp file forces g++ to be used as the linker on Linux.
  set(ACCELERAD_LIBRARY accelerad)
  add_library(${ACCELERAD_LIBRARY} optix_radiance.c optix_ambient.c optix_util.c blank.cpp ${generated_CUDA_files} ${PTX_files})

  # Set source to be included in executables
  set(ACCELERAD_rtrace_files optix_rtrace.c ${PTX_files_rtrace})
  set(ACCELERAD_rpict_files optix_rpict.c ${PTX_files_rpict})
  set(ACCELERAD_rcontrib_files optix_rcontrib.c ${PTX_files_rcontrib})
  set(ACCELERAD_rvu_files optix_rvu.c ${PTX_files_rvu})
  
  # Set build targets that build separately (for CUDA 8+)
  add_custom_target(accelerad_callable ALL SOURCES ${PTX_files_callable})
  add_custom_target(rcontrib_callable ALL SOURCES ${PTX_files_rcontrib_callable})
endif()

add_executable(rtrace rtmain.c rtrace.c duphead.c persist.c ${ACCELERAD_rtrace_files})
target_link_libraries(rtrace ${ACCELERAD_LIBRARY} ${optix_LIBRARY} ${CUDA_CUDART_LIBRARY} raycalls radiance rtrad)

add_executable(rpict rpmain.c rpict.c srcdraw.c duphead.c persist.c ${ACCELERAD_rpict_files})
target_link_libraries(rpict ${ACCELERAD_LIBRARY} ${optix_LIBRARY} ${CUDA_CUDART_LIBRARY} radiance rtrad)

add_executable(lookamb lookamb.c ambio.c)
target_link_libraries(lookamb rtrad)

add_executable(rcontrib rcmain.c rcontrib.c rc2.c rc3.c ${ACCELERAD_rcontrib_files})
target_link_libraries(rcontrib ${ACCELERAD_LIBRARY} ${optix_LIBRARY} ${CUDA_CUDART_LIBRARY} radiance rtrad)

add_executable(mkpmap mkpmap.c)
target_link_libraries(mkpmap radiance rtrad)
add_executable(pmapdump pmapdump.c pmaptype.c pmapparm.c)
target_link_libraries(pmapdump raycalls radiance rtrad)

set(targets_to_install
  lookamb
  mkpmap
  pmapdump
  radiance
  raycalls
  rcontrib
  rpict
  rtrace
)

if(X11_FOUND)
  set(X11_SOURCES x11.c x11twind.c)
  add_definitions(-DHAS_X11)
endif()
if(Qt5Widgets_DIR)
  # set policy to link to qtmain
  cmake_policy(SET CMP0020 OLD)
  include_directories(${Qt5Widgets_INCLUDE_DIRS})
  add_definitions(-DHAS_QT)
endif()
if(Qwt_FOUND)
  add_definitions(-DHAS_QWT)
endif()
if(NOT BUILD_HEADLESS)
  if(X11_FOUND OR Qt5Widgets_DIR)
    add_executable(rvu
      colortab.c
      devcomm.c
      devtable.c
      editline.c
      rv2.c
      rv3.c
      rview.c
      rvmain.c
      ${ACCELERAD_rvu_files}
      ${X11_SOURCES}
    )
    target_link_libraries(rvu ${ACCELERAD_LIBRARY} ${optix_LIBRARY} ${CUDA_CUDART_LIBRARY} raycalls radiance rtrad ${X11_LIBRARIES})
    if(ACCELERAD_GPU STREQUAL "OPTIX9")
      target_compile_definitions(rvu PRIVATE ACCELERAD_NO_OPTIX) # not ported; untested
    endif()
    list(APPEND targets_to_install rvu)

    # only link to rvu-qt-lib if qt is found
    if(Qt5Widgets_DIR)
      target_link_libraries(rvu qtrvu)
    endif()
  endif()
endif()

#add_test(rtrace_version "${EXECUTABLE_OUTPUT_PATH}/rtrace" -version)
#set_tests_properties(rtrace_version PROPERTIES
#  PASS_REGULAR_EXPRESSION "RADIANCE"
#)

install(TARGETS ${targets_to_install}
  RUNTIME DESTINATION "bin"
  LIBRARY DESTINATION "bin"
  ARCHIVE DESTINATION "bin"
)

# Accelerad package (cmake --install <build> --component accelerad): the GPU
# tools under the accelerad_ names that Accelerad 0.7 installs, next to the
# stock Radiance tools of the same build.
if(ACCELERAD_GPU STREQUAL "OPTIX9")
  foreach(tool rtrace rpict rcontrib)
    install(PROGRAMS "$<TARGET_FILE:${tool}>"
      DESTINATION "bin"
      RENAME "accelerad_${tool}${CMAKE_EXECUTABLE_SUFFIX}"
      COMPONENT accelerad
    )
  endforeach()
endif()
file(COPY rayinit.cal
  DESTINATION "${CMAKE_BINARY_DIR}/lib"
)

#install qt.conf & Qt plugins loaded by rvu at runtime. Ignore if we are building as headless
if(NOT BUILD_HEADLESS)
  get_target_property(GIF_PLUGIN Qt5::QGifPlugin LOCATION)
  get_target_property(ICO_PLUGIN Qt5::QICOPlugin LOCATION)
  get_target_property(JPEG_PLUGIN Qt5::QJpegPlugin LOCATION)
  get_target_property(TIFF_PLUGIN Qt5::QTiffPlugin LOCATION)
  install(PROGRAMS "${GIF_PLUGIN}" "${ICO_PLUGIN}" "${JPEG_PLUGIN}" "${TIFF_PLUGIN}"
    DESTINATION "bin/plugins/imageformats"
  )
  install(FILES "${CMAKE_SOURCE_DIR}/InstallRules/qt.conf"
    DESTINATION "bin"
  )

  if(WIN32)
    get_target_property(QPA_PLUGIN Qt5::QWindowsIntegrationPlugin LOCATION)
  elseif(APPLE)
    get_target_property(QPA_PLUGIN Qt5::QCocoaIntegrationPlugin LOCATION)
  elseif(UNIX)
    get_target_property(QPA_PLUGIN Qt5::QXcbIntegrationPlugin LOCATION)
  endif()

  install(PROGRAMS "${QPA_PLUGIN}"
    DESTINATION "bin/plugins/platforms"
  )
endif()
