add_mlir_library(MLIR_StreamHLS_Polyhedral
  IslConversion.cpp
  IslCtxOwner.cpp
  IslObjectOwner.cpp
  PolyhedralIslEvidence.cpp
  PolyhedralEvidenceCore.cpp
  PolyhedralProducerConsumerProof.cpp
  PolyhedralMemoryPlan.cpp
  PolyhedralScheduleTree.cpp
  PolyhedralAccess.cpp
  PolyhedralAccessFootprint.cpp
  PolyhedralGuardDomain.cpp
  PolyhedralAnalysisUtils.cpp
  PolyhedralDataflowGraph.cpp
  PolyhedralDependence.cpp
  PolyhedralDependenceFact.cpp
  PolyhedralDependenceDistance.cpp
  PolyhedralWawDiagnostics.cpp
  PolyhedralFlowWawDiagnostics.cpp
  PolyhedralDump.cpp
  PolyhedralIds.cpp
  PolyhedralReduction.cpp
  PolyhedralArrayBanking.cpp
  PolyhedralPartition.cpp
  PolyhedralHlsPrep.cpp
  PolyhedralScop.cpp
  PolyhedralScopBuilder.cpp
  PolyhedralSliceUtils.cpp
  PolyhedralStmt.cpp

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRFuncDialect
  MLIRIR
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIR_StreamHLS_Support
)

if(STREAMHLS_ENABLE_POLYHEDRAL)
  target_link_libraries(MLIR_StreamHLS_Polyhedral PUBLIC PollyISL)
endif()
