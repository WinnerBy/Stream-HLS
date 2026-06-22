/*
 * Copyright (c) 2024 Suhail Basalama
 *
 * This software is released under the MIT License.
 * https://opensource.org/licenses/MIT
 */

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "streamhls/Transforms/Passes.h"

#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/ctx.h"
#include "isl/isl-noexceptions.h"
#include "isl/set.h"
#endif

#include <memory>
#include <cstdlib>
#include <string>

using namespace mlir;
using namespace streamhls;

#define DEBUG_TYPE "streamhls-dump-polyhedral-info"

namespace {

struct PolyhedralCounters {
  unsigned affineForOps = 0;
  unsigned affineLoadOps = 0;
  unsigned affineStoreOps = 0;
};

static void collectCounters(func::FuncOp func, PolyhedralCounters &counters) {
  func.walk([&](affine::AffineForOp) { ++counters.affineForOps; });
  func.walk([&](affine::AffineLoadOp) { ++counters.affineLoadOps; });
  func.walk([&](affine::AffineStoreOp) { ++counters.affineStoreOps; });
}

static void printISLSmokeTest(llvm::raw_ostream &os) {
#if STREAMHLS_ENABLE_POLYHEDRAL
  isl_ctx *ctx = isl_ctx_alloc();
  isl_set *set = isl_set_read_from_str(ctx, "{ [i] : 0 <= i < 4 }");
  char *setStr = isl_set_to_str(set);
  os << "  isl-smoke: " << (setStr ? setStr : "<failed>") << "\n";
  free(setStr);
  isl_set_free(set);
  isl_ctx_free(ctx);
#else
  os << "  isl-smoke: disabled (configure with STREAMHLS_ENABLE_POLYHEDRAL=ON)\n";
#endif
}

static void printHuman(func::FuncOp func, const PolyhedralCounters &counters,
                       llvm::StringRef stageName, bool withDfg,
                       bool computeDeps, llvm::raw_ostream &os) {
  os << "streamhls-dump-polyhedral-info\n";
  os << "  function: " << func.getSymName() << "\n";
  os << "  stage: " << stageName << "\n";
  os << "  affine.for: " << counters.affineForOps << "\n";
  os << "  affine.load: " << counters.affineLoadOps << "\n";
  os << "  affine.store: " << counters.affineStoreOps << "\n";
  os << "  with-dfg: " << (withDfg ? "requested" : "false") << "\n";
  os << "  compute-deps: " << (computeDeps ? "requested" : "false") << "\n";
  printISLSmokeTest(os);
}

static void printJson(func::FuncOp func, const PolyhedralCounters &counters,
                      llvm::StringRef stageName, bool withDfg,
                      bool computeDeps, llvm::raw_ostream &os) {
  os << "{\n";
  os << "  \"pass\": \"streamhls-dump-polyhedral-info\",\n";
  os << "  \"function\": \"" << func.getSymName() << "\",\n";
  os << "  \"stage\": \"" << stageName << "\",\n";
  os << "  \"affine_for\": " << counters.affineForOps << ",\n";
  os << "  \"affine_load\": " << counters.affineLoadOps << ",\n";
  os << "  \"affine_store\": " << counters.affineStoreOps << ",\n";
  os << "  \"with_dfg_requested\": " << (withDfg ? "true" : "false") << ",\n";
  os << "  \"compute_deps_requested\": " << (computeDeps ? "true" : "false")
     << ",\n";
#if STREAMHLS_ENABLE_POLYHEDRAL
  os << "  \"isl_smoke\": \"enabled\"\n";
#else
  os << "  \"isl_smoke\": \"disabled\"\n";
#endif
  os << "}\n";
}

struct DumpPolyhedralInfo
    : public DumpPolyhedralInfoBase<DumpPolyhedralInfo> {
  DumpPolyhedralInfo() = default;
  DumpPolyhedralInfo(std::string argDumpFile, std::string argFormat,
                     std::string argStageName, bool argWithDfg,
                     bool argComputeDeps) {
    dumpFile = argDumpFile;
    format = argFormat;
    stageName = argStageName;
    withDfg = argWithDfg;
    computeDeps = argComputeDeps;
  }

  void runOnOperation() override {
    auto func = getOperation();
    PolyhedralCounters counters;
    collectCounters(func, counters);

    auto emit = [&](llvm::raw_ostream &os) {
      if (format == "json")
        printJson(func, counters, stageName, withDfg, computeDeps, os);
      else
        printHuman(func, counters, stageName, withDfg, computeDeps, os);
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
    bool withDfg, bool computeDeps) {
  return std::make_unique<DumpPolyhedralInfo>(dumpFile, format, stageName,
                                              withDfg, computeDeps);
}
