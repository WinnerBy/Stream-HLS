add_mlir_library(MLIR_StreamHLS_Polyhedral
  IslConversion.cpp
  PolyhedralAccess.cpp
  PolyhedralAnalysisUtils.cpp
  PolyhedralDump.cpp
  PolyhedralIds.cpp
  PolyhedralScop.cpp
  PolyhedralScopBuilder.cpp
  PolyhedralStmt.cpp

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRFuncDialect
  MLIRIR
  MLIRSupport
  MLIR_StreamHLS_Support
)

if(STREAMHLS_ENABLE_POLYHEDRAL)
  target_link_libraries(MLIR_StreamHLS_Polyhedral PUBLIC PollyISL)
endif()
