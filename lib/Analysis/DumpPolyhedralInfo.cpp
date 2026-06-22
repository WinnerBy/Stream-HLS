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
  DumpPolyhedralInfo(std::string argDumpFile, std::string argFormat,
                     std::string argStageName, bool argWithDfg,
                     bool argComputeDeps, bool argDumpDataflowGraph,
                     bool argDumpPartitionOpportunities,
                     bool argDumpHlsPrepPlan,
                     std::string argSourceKind, std::string argPrepPipeline,
                     unsigned argPrepPassCount, std::string argValidationMode) {
    dumpFile = argDumpFile;
    format = argFormat;
    stageName = argStageName;
    withDfg = argWithDfg;
    computeDeps = argComputeDeps;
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
    options.dumpDataflowGraph = dumpDataflowGraph;
    options.dumpPartitionOpportunities = dumpPartitionOpportunities;
    options.dumpHlsPrepPlan = dumpHlsPrepPlan;

    polyhedral::PolyhedralScopBuilder builder;
    auto scop = builder.build(func, options);

    auto emit = [&](llvm::raw_ostream &os) {
      if (format == "json")
        polyhedral::dumpPolyhedralScopJson(scop, withDfg, computeDeps,
                                           dumpDataflowGraph,
                                           dumpPartitionOpportunities,
                                           dumpHlsPrepPlan, os);
      else
        polyhedral::dumpPolyhedralScopHuman(scop, withDfg, computeDeps,
                                            dumpDataflowGraph,
                                            dumpPartitionOpportunities,
                                            dumpHlsPrepPlan, os);
    };

    if (dumpFile.empty()) {
      emit(llvm::errs());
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
    emit(file);
  }
};

} // namespace

std::unique_ptr<Pass> streamhls::createDumpPolyhedralInfoPass(
    std::string dumpFile, std::string format, std::string stageName,
    bool withDfg, bool computeDeps, bool dumpDataflowGraph,
    bool dumpPartitionOpportunities, bool dumpHlsPrepPlan,
    std::string sourceKind, std::string prepPipeline, unsigned prepPassCount,
    std::string validationMode) {
  return std::make_unique<DumpPolyhedralInfo>(
      dumpFile, format, stageName, withDfg, computeDeps, dumpDataflowGraph,
      dumpPartitionOpportunities, dumpHlsPrepPlan, sourceKind, prepPipeline,
      prepPassCount, validationMode);
}
