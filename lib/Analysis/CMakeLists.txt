file(GLOB globbed *.cpp)

add_mlir_library(MLIR_StreamHLS_Analysis
  ${globbed}
  
  DEPENDS
  MLIR_StreamHLS_TransformsIncGen

  LINK_LIBS PUBLIC
  MLIR_StreamHLS_Support
  MLIRPass
  )

if(STREAMHLS_ENABLE_POLYHEDRAL)
  if(TARGET PollyISL)
    target_link_libraries(MLIR_StreamHLS_Analysis PUBLIC PollyISL)
    target_compile_definitions(MLIR_StreamHLS_Analysis PUBLIC
      STREAMHLS_ENABLE_POLYHEDRAL=1)
  else()
    message(FATAL_ERROR
      "STREAMHLS_ENABLE_POLYHEDRAL requires the PollyISL target. "
      "Build LLVM with the polly project enabled or disable this option.")
  endif()
endif()
