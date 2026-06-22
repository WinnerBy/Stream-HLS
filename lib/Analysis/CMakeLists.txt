file(GLOB globbed *.cpp)

if(STREAMHLS_ENABLE_POLYHEDRAL)
  if(TARGET PollyISL)
    set(STREAMHLS_POLLY_ISL_INCLUDE_DIR
      "${STREAMHLS_ROOT_DIR}/extern/llvm-project/polly/lib/External/isl/include")
    set(STREAMHLS_POLLY_ISL_BUILD_INCLUDE_DIR
      "${STREAMHLS_ROOT_DIR}/extern/llvm-project/build/tools/polly/lib/External/isl/include")
    add_compile_definitions(STREAMHLS_ENABLE_POLYHEDRAL=1)
    include_directories(
      ${STREAMHLS_POLLY_ISL_INCLUDE_DIR}
      ${STREAMHLS_POLLY_ISL_BUILD_INCLUDE_DIR})
  else()
    message(FATAL_ERROR
      "STREAMHLS_ENABLE_POLYHEDRAL requires the PollyISL target. "
      "Build LLVM with the polly project enabled or disable this option.")
  endif()
endif()

add_subdirectory(Polyhedral)

add_mlir_library(MLIR_StreamHLS_Analysis
  ${globbed}
  
  DEPENDS
  MLIR_StreamHLS_TransformsIncGen

  LINK_LIBS PUBLIC
  MLIR_StreamHLS_Polyhedral
  MLIR_StreamHLS_Support
  MLIRPass
  )

if(STREAMHLS_ENABLE_POLYHEDRAL)
  target_link_libraries(MLIR_StreamHLS_Analysis PUBLIC PollyISL)
endif()
