/*
 * Copyright (c) 2024 Suhail Basalama
 *
 * This software is released under the MIT License.
 * https://opensource.org/licenses/MIT
 */

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDump.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScopBuilder.h"
#include "streamhls/Transforms/Passes.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include <memory>
#include <string>

using namespace mlir;
using namespace streamhls;

#define DEBUG_TYPE "streamhls-dump-polyhedral-info"

namespace {

struct DumpPolyhedralInfo
    : public DumpPolyhedralInfoBase<DumpPolyhedralInfo> {
  DumpPolyhedralInfo() = default;
  DumpPolyhedralInfo(std::string argDumpFile, std::string argSidecarOutput,
                     std::string argFormat, std::string argStageName,
                     bool argWithDfg, bool argComputeDeps, bool argEnableFlowWaw,
                     bool argDumpDataflowGraph,
                     bool argDumpPartitionOpportunities,
                     bool argDumpHlsPrepPlan, std::string argSourceKind,
                     std::string argPrepPipeline, unsigned argPrepPassCount,
                     std::string argValidationMode) {
    dumpFile = argDumpFile;
    sidecarOutput = argSidecarOutput;
    format = argFormat;
    stageName = argStageName;
    withDfg = argWithDfg;
    computeDeps = argComputeDeps;
    enableFlowWaw = argEnableFlowWaw;
    dumpDataflowGraph = argDumpDataflowGraph;
    dumpPartitionOpportunities = argDumpPartitionOpportunities;
    dumpHlsPrepPlan = argDumpHlsPrepPlan;
    sourceKind = argSourceKind;
    prepPipeline = argPrepPipeline;
    prepPassCount = argPrepPassCount;
    validationMode = argValidationMode;
  }

  void runOnOperation() override {
    auto func = getOperation();
    polyhedral::PolyhedralBuildOptions options;
    options.stageName = stageName;
    options.sourceKind = sourceKind;
    options.prepPipeline = prepPipeline;
    options.prepPassCount = prepPassCount;
    options.validationMode = validationMode;
    options.computeFlowSmoke = computeDeps;
    options.enableFlowWaw = enableFlowWaw;
    options.dumpDataflowGraph = dumpDataflowGraph;
    options.dumpPartitionOpportunities = dumpPartitionOpportunities;
    options.dumpHlsPrepPlan = dumpHlsPrepPlan;

    polyhedral::PolyhedralScopBuilder builder;
    auto scop = builder.build(func, options);

    auto emitJson = [&](llvm::raw_ostream &os) {
      polyhedral::dumpPolyhedralScopJson(scop, withDfg, computeDeps,
                                         dumpDataflowGraph,
                                         dumpPartitionOpportunities,
                                         dumpHlsPrepPlan, os);
    };
    auto emitHuman = [&](llvm::raw_ostream &os) {
      polyhedral::dumpPolyhedralScopHuman(scop, withDfg, computeDeps,
                                          dumpDataflowGraph,
                                          dumpPartitionOpportunities,
                                          dumpHlsPrepPlan, os);
    };

    auto writeJsonToFile = [&](llvm::StringRef path) -> bool {
      std::error_code error;
      llvm::raw_fd_ostream file(path, error, llvm::sys::fs::OF_Text);
      if (error) {
        llvm::errs() << "cannot open polyhedral JSON sidecar " << path << ": "
                     << error.message() << "\n";
        return false;
      }
      emitJson(file);
      return true;
    };

    if (!sidecarOutput.empty() && !writeJsonToFile(sidecarOutput))
      signalPassFailure();

    if (format == "json") {
      if (!dumpFile.empty()) {
        if (!writeJsonToFile(dumpFile))
          signalPassFailure();
      } else if (sidecarOutput.empty()) {
        emitJson(llvm::errs());
      }
      return;
    }

    if (dumpFile.empty()) {
      emitHuman(llvm::errs());
      return;
    }

    std::error_code error;
    llvm::raw_fd_ostream file(dumpFile, error, llvm::sys::fs::OF_Text);
    if (error) {
      llvm::errs() << "cannot open polyhedral dump file " << dumpFile << ": "
                   << error.message() << "\n";
      signalPassFailure();
      return;
    }
    emitHuman(file);
  }
};

} // namespace

std::unique_ptr<Pass> streamhls::createDumpPolyhedralInfoPass(
    std::string dumpFile, std::string sidecarOutput, std::string format,
    std::string stageName, bool withDfg, bool computeDeps, bool enableFlowWaw,
    bool dumpDataflowGraph, bool dumpPartitionOpportunities,
    bool dumpHlsPrepPlan, std::string sourceKind, std::string prepPipeline,
    unsigned prepPassCount, std::string validationMode) {
  return std::make_unique<DumpPolyhedralInfo>(
      dumpFile, sidecarOutput, format, stageName, withDfg, computeDeps,
      enableFlowWaw, dumpDataflowGraph, dumpPartitionOpportunities,
      dumpHlsPrepPlan, sourceKind, prepPipeline, prepPassCount, validationMode);
}
