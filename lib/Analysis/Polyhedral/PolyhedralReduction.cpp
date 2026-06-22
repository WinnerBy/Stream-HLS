#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralSliceUtils.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyReductionKind(
    PolyhedralReductionKind kind) {
  switch (kind) {
  case PolyhedralReductionKind::NotReduction:
    return "not_reduction";
  case PolyhedralReductionKind::SameMemrefReadWrite:
    return "same_memref_read_write";
  case PolyhedralReductionKind::ReadModifyWrite:
    return "read_modify_write";
  case PolyhedralReductionKind::LoopCarriedAccumulator:
    return "loop_carried_accumulator";
  case PolyhedralReductionKind::InitUpdateFinalCandidate:
    return "init_update_final_candidate";
  case PolyhedralReductionKind::PrivateScalarCandidate:
    return "private_scalar_candidate";
  case PolyhedralReductionKind::PartialSumStreamCandidate:
    return "partial_sum_stream_candidate";
  case PolyhedralReductionKind::UnknownReduction:
    return "unknown_reduction";
  }
  return "unknown_reduction";
}

const char *mlir::streamhls::polyhedral::stringifyReductionCompleteness(
    PolyhedralReductionCompleteness completeness) {
  switch (completeness) {
  case PolyhedralReductionCompleteness::Complete:
    return "complete";
  case PolyhedralReductionCompleteness::Partial:
    return "partial";
  case PolyhedralReductionCompleteness::Experimental:
    return "experimental";
  case PolyhedralReductionCompleteness::Unavailable:
    return "unavailable";
  }
  return "unavailable";
}

const char *mlir::streamhls::polyhedral::stringifyAccumulatorOpKind(
    PolyhedralAccumulatorOpKind opKind) {
  switch (opKind) {
  case PolyhedralAccumulatorOpKind::Add:
    return "add";
  case PolyhedralAccumulatorOpKind::Mul:
    return "mul";
  case PolyhedralAccumulatorOpKind::MulAdd:
    return "mul_add";
  case PolyhedralAccumulatorOpKind::Sub:
    return "sub";
  case PolyhedralAccumulatorOpKind::Min:
    return "min";
  case PolyhedralAccumulatorOpKind::Max:
    return "max";
  case PolyhedralAccumulatorOpKind::Unknown:
    return "unknown";
  }
  return "unknown";
}

namespace {

static void appendUnique(llvm::SmallVectorImpl<unsigned> &values,
                         unsigned value) {
  if (!llvm::is_contained(values, value))
    values.push_back(value);
}

static bool isAvailableText(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static std::string operationName(mlir::Operation *op) {
  if (!op)
    return "<none>";
  return op->getName().getStringRef().str();
}

static bool isMemrefScalarLike(const PolyhedralScop &scop, unsigned memrefId) {
  if (memrefId >= scop.memrefs.size())
    return false;
  mlir::Value memref = scop.memrefs[memrefId];
  auto shaped = memref.getType().dyn_cast<mlir::ShapedType>();
  if (!shaped || !shaped.hasStaticShape())
    return false;
  int64_t elements = 1;
  for (int64_t dim : shaped.getShape()) {
    if (dim <= 0)
      return false;
    elements *= dim;
  }
  return elements == 1;
}

static PolyhedralAccumulatorOpKind
recognizeAccumulatorOp(llvm::ArrayRef<mlir::Operation *> ops) {
  bool hasAdd = false;
  bool hasMul = false;
  bool hasSub = false;

  for (mlir::Operation *op : ops) {
    if (!op)
      continue;
    if (mlir::isa<mlir::arith::AddFOp, mlir::arith::AddIOp>(op))
      hasAdd = true;
    else if (mlir::isa<mlir::arith::MulFOp, mlir::arith::MulIOp>(op))
      hasMul = true;
    else if (mlir::isa<mlir::arith::SubFOp, mlir::arith::SubIOp>(op))
      hasSub = true;
  }

  if (hasMul && hasAdd)
    return PolyhedralAccumulatorOpKind::MulAdd;
  if (hasAdd)
    return PolyhedralAccumulatorOpKind::Add;
  if (hasMul)
    return PolyhedralAccumulatorOpKind::Mul;
  if (hasSub)
    return PolyhedralAccumulatorOpKind::Sub;
  return PolyhedralAccumulatorOpKind::Unknown;
}

static std::string summarizeAccumulatorOps(llvm::ArrayRef<mlir::Operation *> ops) {
  PolyhedralAccumulatorOpKind kind = recognizeAccumulatorOp(ops);
  if (kind == PolyhedralAccumulatorOpKind::Unknown) {
    if (ops.empty())
      return "no internal ops in backward slice";
    std::string text;
    llvm::raw_string_ostream os(text);
    os << "unrecognized update ops:";
    unsigned shown = 0;
    for (mlir::Operation *op : ops) {
      if (shown++ >= 4) {
        os << " ...";
        break;
      }
      os << " " << operationName(op);
    }
    return os.str();
  }
  std::string text = stringifyAccumulatorOpKind(kind);
  if (kind == PolyhedralAccumulatorOpKind::Sub)
    text += " (non-commutative warning)";
  return text;
}

static bool storeDependsOnMemrefLoad(const PolyhedralStmt &stmt,
                                     const PolyhedralScop &scop,
                                     unsigned memrefId) {
  auto storeOp = mlir::dyn_cast<mlir::affine::AffineStoreOp>(stmt.rootOp);
  if (!storeOp)
    return false;

  BackwardSliceResult slice = collectConservativeBackwardSlice(storeOp);
  if (!slice.success)
    return false;

  for (mlir::Operation *loadOp : slice.loadOps) {
    auto affineLoad = mlir::dyn_cast<mlir::affine::AffineLoadOp>(loadOp);
    if (!affineLoad)
      continue;
    for (AccessId aid : stmt.accessInstanceIds) {
      if (aid >= scop.accessInstances.size())
        continue;
      const PolyhedralAccess &access = scop.accessInstances[aid];
      if (access.op == loadOp && access.memrefId == memrefId &&
          access.kind == AccessKind::Read)
        return true;
    }
  }
  return false;
}

static void collectAccessInstances(const PolyhedralScop &scop, unsigned stmtId,
                                   unsigned memrefId, AccessKind kind,
                                   llvm::SmallVectorImpl<unsigned> &out) {
  if (stmtId >= scop.statements.size())
    return;
  for (AccessId aid : scop.statements[stmtId].accessInstanceIds) {
    if (aid >= scop.accessInstances.size())
      continue;
    const PolyhedralAccess &access = scop.accessInstances[aid];
    if (access.memrefId == memrefId && access.kind == kind)
      appendUnique(out, aid);
  }
}

static const PolyhedralDataflowEdge *
findSelfRawEdge(const PolyhedralDataflowGraph &pdfg, unsigned nodeId,
                int memrefId) {
  for (const PolyhedralDataflowEdge &edge : pdfg.edges) {
    if (edge.srcNodeId == nodeId && edge.dstNodeId == nodeId &&
        edge.memrefId == memrefId &&
        edge.kind == PolyhedralDataflowEdgeKind::RAW)
      return &edge;
  }
  return nullptr;
}

static bool nodeHasWarOnMemref(const PolyhedralDataflowGraph &pdfg,
                               unsigned nodeId, int memrefId) {
  for (const PolyhedralDataflowEdge &edge : pdfg.edges) {
    if (edge.kind != PolyhedralDataflowEdgeKind::WAR)
      continue;
    if (edge.memrefId == memrefId &&
        (edge.srcNodeId == nodeId || edge.dstNodeId == nodeId))
      return true;
    if (llvm::is_contained(edge.attributedMemrefIds,
                           static_cast<unsigned>(memrefId)) &&
        (edge.srcNodeId == nodeId || edge.dstNodeId == nodeId))
      return true;
  }
  return false;
}

static bool memrefHasWawHazard(const PolyhedralDataflowGraph &pdfg,
                               int memrefId) {
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> writers;
  for (const PolyhedralDataflowNode &node : pdfg.nodes) {
    if (llvm::is_contained(node.writeMemrefIds, static_cast<unsigned>(memrefId)))
      appendUnique(writers[memrefId], node.nodeId);
  }
  return writers[memrefId].size() > 1;
}

static bool isInitLikeStmt(const PolyhedralScop &scop, unsigned stmtId,
                         unsigned memrefId) {
  if (stmtId >= scop.statements.size())
    return false;
  llvm::SmallVector<unsigned, 4> reads;
  llvm::SmallVector<unsigned, 4> writes;
  collectAccessInstances(scop, stmtId, memrefId, AccessKind::Read, reads);
  collectAccessInstances(scop, stmtId, memrefId, AccessKind::MustWrite, writes);
  if (writes.empty() || !reads.empty())
    return false;
  auto storeOp = mlir::dyn_cast<mlir::affine::AffineStoreOp>(
      scop.statements[stmtId].rootOp);
  if (!storeOp)
    return false;
  BackwardSliceResult slice = collectConservativeBackwardSlice(storeOp);
  return (slice.success && slice.loadOps.empty()) || !slice.success;
}

static bool findFinalWriteback(const PolyhedralScop &scop, unsigned accMemrefId,
                               unsigned updateStmtId, std::string &summary) {
  if (updateStmtId >= scop.statements.size())
    return false;
  unsigned updateOrder = scop.statements[updateStmtId].lexicalOrder;
  for (const PolyhedralStmt &stmt : scop.statements) {
    if (stmt.lexicalOrder <= updateOrder)
      continue;
    llvm::SmallVector<unsigned, 4> accReads;
    collectAccessInstances(scop, stmt.stmtId, accMemrefId, AccessKind::Read,
                           accReads);
    if (accReads.empty())
      continue;
    for (AccessId aid : stmt.accessInstanceIds) {
      if (aid >= scop.accessInstances.size())
        continue;
      const PolyhedralAccess &access = scop.accessInstances[aid];
      if (access.kind == AccessKind::MustWrite &&
          access.memrefId != accMemrefId) {
        summary = "final writeback from M" + std::to_string(accMemrefId) +
                  " to M" + std::to_string(access.memrefId) + " in S" +
                  std::to_string(stmt.stmtId);
        return true;
      }
    }
  }
  return false;
}

static void analyzeInitUpdateFinal(PolyhedralReductionCandidate &candidate,
                                   const PolyhedralScop &scop) {
  if (candidate.memrefId < 0)
    return;

  unsigned memrefId = static_cast<unsigned>(candidate.memrefId);
  unsigned updateStmtId = candidate.nodeId;
  bool sawInit = false;
  bool sawFinal = false;

  for (const PolyhedralStmt &stmt : scop.statements) {
    if (stmt.stmtId == updateStmtId)
      continue;
    if (stmt.lexicalOrder <
        scop.statements[updateStmtId].lexicalOrder) {
      if (isInitLikeStmt(scop, stmt.stmtId, memrefId)) {
        sawInit = true;
        candidate.initSummary =
            "init-like write to M" + std::to_string(memrefId) + " in S" +
            std::to_string(stmt.stmtId);
      }
    }
  }

  std::string finalSummary;
  if (findFinalWriteback(scop, memrefId, updateStmtId, finalSummary)) {
    sawFinal = true;
    candidate.finalWriteSummary = finalSummary;
  }

  if (sawInit || sawFinal) {
    candidate.kind = PolyhedralReductionKind::InitUpdateFinalCandidate;
    candidate.completeness =
        (sawInit && sawFinal)
            ? PolyhedralReductionCompleteness::Partial
            : PolyhedralReductionCompleteness::Experimental;
    if (!sawInit)
      candidate.reason += "; init pattern not identified";
    if (!sawFinal)
      candidate.reason += "; final writeback not identified";
  }
}

static bool hasGuardedWrite(const PolyhedralScop &scop,
                            llvm::ArrayRef<unsigned> writeInstanceIds) {
  for (unsigned aid : writeInstanceIds) {
    if (aid >= scop.accessInstances.size())
      continue;
    if (scop.accessInstances[aid].guardKind != GuardKind::None)
      return true;
  }
  return false;
}

static PolyhedralReductionCandidate
buildCandidate(unsigned reductionId, const PolyhedralScop &scop,
               const PolyhedralDataflowGraph &pdfg, unsigned nodeId,
               unsigned memrefId) {
  PolyhedralReductionCandidate candidate;
  candidate.reductionId = reductionId;
  candidate.nodeId = nodeId;
  candidate.stmtIds.push_back(nodeId);
  candidate.memrefId = static_cast<int>(memrefId);

  collectAccessInstances(scop, nodeId, memrefId, AccessKind::Read,
                         candidate.readAccessInstanceIds);
  collectAccessInstances(scop, nodeId, memrefId, AccessKind::MustWrite,
                         candidate.writeAccessInstanceIds);

  const PolyhedralStmt &stmt = scop.statements[nodeId];
  candidate.kind = PolyhedralReductionKind::SameMemrefReadWrite;
  candidate.completeness = PolyhedralReductionCompleteness::Partial;
  candidate.reason =
      "same node reads and writes memref M" + std::to_string(memrefId);

  if (storeDependsOnMemrefLoad(stmt, scop, memrefId)) {
    candidate.kind = PolyhedralReductionKind::ReadModifyWrite;
    candidate.reason =
        "store value depends on load from same memref via backward slice";
    candidate.opKind = recognizeAccumulatorOp(stmt.internalOps);
    candidate.updateOpSummary = summarizeAccumulatorOps(stmt.internalOps);
    if (candidate.opKind == PolyhedralAccumulatorOpKind::Sub)
      candidate.reason += "; non-commutative subtract update";
  } else {
    candidate.reason +=
        "; store value does not depend on prior load (not read-modify-write)";
  }

  const PolyhedralDataflowEdge *selfEdge =
      findSelfRawEdge(pdfg, nodeId, candidate.memrefId);
  if (selfEdge) {
    candidate.dependenceSummary = selfEdge->relationText;
    candidate.distanceSummary = selfEdge->distanceSummary;
    if (candidate.kind == PolyhedralReductionKind::ReadModifyWrite) {
      if (selfEdge->distanceKind == PolyhedralDistanceKind::Constant ||
          selfEdge->distanceKind == PolyhedralDistanceKind::SameIteration) {
        candidate.kind = PolyhedralReductionKind::LoopCarriedAccumulator;
        candidate.completeness = PolyhedralReductionCompleteness::Experimental;
        candidate.reason =
            "read-modify-write with self RAW dependence; loop-carried distance " +
            selfEdge->distanceSummary;
        if (!isMemrefScalarLike(scop, memrefId)) {
          candidate.kind = PolyhedralReductionKind::PartialSumStreamCandidate;
          candidate.reason +=
              "; array-backed accumulator is a partial-sum stream candidate";
        }
      } else {
        candidate.reason +=
            "; self RAW present but distance not proven loop-carried";
      }
    }
  } else if (candidate.kind == PolyhedralReductionKind::ReadModifyWrite &&
             stmt.loopBand.size() > 0) {
    candidate.reason +=
        "; RMW in loop but no self RAW edge (same-iteration accumulator possible)";
    candidate.completeness = PolyhedralReductionCompleteness::Experimental;
  }

  if (isMemrefScalarLike(scop, memrefId) &&
      candidate.kind != PolyhedralReductionKind::PartialSumStreamCandidate &&
      candidate.kind != PolyhedralReductionKind::InitUpdateFinalCandidate) {
    if (candidate.kind == PolyhedralReductionKind::LoopCarriedAccumulator ||
        candidate.kind == PolyhedralReductionKind::ReadModifyWrite)
      candidate.kind = PolyhedralReductionKind::PrivateScalarCandidate;
  }

  analyzeInitUpdateFinal(candidate, scop);

  candidate.hasGuardedFinalWrite =
      hasGuardedWrite(scop, candidate.writeAccessInstanceIds);
  candidate.hasWawHazard = memrefHasWawHazard(pdfg, candidate.memrefId);
  candidate.hasWarHazard =
      nodeHasWarOnMemref(pdfg, nodeId, candidate.memrefId);

  const PolyhedralDataflowNode *node = nullptr;
  for (const PolyhedralDataflowNode &n : pdfg.nodes) {
    if (n.nodeId == nodeId) {
      node = &n;
      break;
    }
  }
  candidate.hasUnsupported =
      (node && (node->hasIncompleteCoverage || node->hasSymbolicBounds)) ||
      !isAvailableText(stmt.islDomainText) ||
      !isAvailableText(stmt.islScheduleText);

  if (candidate.hasGuardedFinalWrite)
    candidate.reason += "; guarded write on accumulator memref";
  if (candidate.hasWawHazard)
    candidate.reason += "; multi-writer WAW hazard on memref";
  if (candidate.hasWarHazard)
    candidate.reason += "; WAR hazard on memref";
  if (candidate.hasUnsupported)
    candidate.reason += "; incomplete or unsupported coverage";

  if (candidate.kind == PolyhedralReductionKind::UnknownReduction)
    candidate.completeness = PolyhedralReductionCompleteness::Unavailable;
  else if (candidate.completeness == PolyhedralReductionCompleteness::Partial &&
           candidate.kind == PolyhedralReductionKind::ReadModifyWrite &&
           candidate.opKind != PolyhedralAccumulatorOpKind::Unknown)
    candidate.completeness = PolyhedralReductionCompleteness::Experimental;

  return candidate;
}

static const PolyhedralReductionCandidate *
findReductionForEdge(llvm::ArrayRef<PolyhedralReductionCandidate> reductions,
                     unsigned nodeId, int memrefId) {
  for (const PolyhedralReductionCandidate &reduction : reductions) {
    if (reduction.memrefId == memrefId && reduction.nodeId == nodeId)
      return &reduction;
  }
  return nullptr;
}

} // namespace

llvm::SmallVector<PolyhedralReductionCandidate, 8>
mlir::streamhls::polyhedral::detectPolyhedralReductions(
    const PolyhedralScop &scop, const PolyhedralDataflowGraph &pdfg) {
  llvm::SmallVector<PolyhedralReductionCandidate, 8> reductions;
  unsigned nextId = 0;

  for (const PolyhedralDataflowNode &node : pdfg.nodes) {
    llvm::DenseSet<unsigned> commonMemrefs;
    for (unsigned memrefId : node.readMemrefIds) {
      if (llvm::is_contained(node.writeMemrefIds, memrefId))
        commonMemrefs.insert(memrefId);
    }

    for (unsigned memrefId : commonMemrefs) {
      PolyhedralReductionCandidate candidate =
          buildCandidate(nextId++, scop, pdfg, node.nodeId, memrefId);
      if (candidate.kind != PolyhedralReductionKind::NotReduction)
        reductions.push_back(std::move(candidate));
    }
  }

  return reductions;
}

void mlir::streamhls::polyhedral::applyReductionDiagnostics(
    PolyhedralScop &scop, PolyhedralDataflowGraph &pdfg) {
  for (PolyhedralDataflowNode &node : pdfg.nodes) {
    node.isReductionCandidate = false;
    node.reductionIds.clear();
    node.reductionKind.clear();
    node.reductionReason.clear();

    for (const PolyhedralReductionCandidate &reduction : scop.reductions) {
      if (reduction.nodeId != node.nodeId)
        continue;
      node.isReductionCandidate = true;
      appendUnique(node.reductionIds, reduction.reductionId);
      if (!node.reductionKind.empty())
        node.reductionKind += ",";
      node.reductionKind += stringifyReductionKind(reduction.kind);
      if (!node.reductionReason.empty())
        node.reductionReason += "; ";
      node.reductionReason += reduction.reason;
    }
  }

  for (PolyhedralDataflowEdge &edge : pdfg.edges) {
    const PolyhedralReductionCandidate *srcRed =
        edge.memrefId >= 0
            ? findReductionForEdge(scop.reductions, edge.srcNodeId, edge.memrefId)
            : nullptr;
    const PolyhedralReductionCandidate *dstRed =
        edge.memrefId >= 0 && edge.dstNodeId != edge.srcNodeId
            ? findReductionForEdge(scop.reductions, edge.dstNodeId, edge.memrefId)
            : nullptr;
    const PolyhedralReductionCandidate *red = srcRed ? srcRed : dstRed;
    if (!red)
      continue;

    if (edge.kind == PolyhedralDataflowEdgeKind::RAW &&
        edge.srcNodeId == edge.dstNodeId) {
      edge.fifoCandidate = PolyhedralFifoCandidate::No;
      edge.fifoReason = "accumulator/reduction self-dependence requires specialized handling";
      if (red->kind == PolyhedralReductionKind::PartialSumStreamCandidate) {
        edge.fifoCandidate = PolyhedralFifoCandidate::Maybe;
        edge.fifoReason =
            "partial-sum stream candidate; reduction legality not proven";
      } else if (red->kind == PolyhedralReductionKind::LoopCarriedAccumulator ||
                 red->kind == PolyhedralReductionKind::ReadModifyWrite) {
        edge.fifoCandidate = PolyhedralFifoCandidate::Maybe;
        edge.fifoReason =
            "accumulator/reduction requires specialized handling (not direct FIFO)";
      }
      edge.streamability = PolyhedralStreamability::MaybeStreamable;
      edge.streamabilityReason =
          "maybe-streamable: " + std::string(stringifyReductionKind(red->kind)) +
          " on memref M" + std::to_string(red->memrefId);
    } else if (red->kind != PolyhedralReductionKind::SameMemrefReadWrite) {
      if (edge.fifoCandidate == PolyhedralFifoCandidate::Yes) {
        edge.fifoCandidate = PolyhedralFifoCandidate::Maybe;
        edge.fifoReason =
            "reduction memref on edge path; direct FIFO not recommended";
      }
    }
  }

  PolyhedralDataflowFeatures &features = pdfg.features;
  features.reductionCandidateCount = 0;
  features.readModifyWriteCount = 0;
  features.loopCarriedAccumulatorCount = 0;
  features.initUpdateFinalCandidateCount = 0;
  features.partialSumStreamCandidateCount = 0;
  features.privateScalarCandidateCount = 0;
  features.unknownReductionCount = 0;

  for (const PolyhedralReductionCandidate &reduction : scop.reductions) {
    ++features.reductionCandidateCount;
    switch (reduction.kind) {
    case PolyhedralReductionKind::ReadModifyWrite:
      ++features.readModifyWriteCount;
      break;
    case PolyhedralReductionKind::LoopCarriedAccumulator:
      ++features.loopCarriedAccumulatorCount;
      break;
    case PolyhedralReductionKind::InitUpdateFinalCandidate:
      ++features.initUpdateFinalCandidateCount;
      break;
    case PolyhedralReductionKind::PartialSumStreamCandidate:
      ++features.partialSumStreamCandidateCount;
      break;
    case PolyhedralReductionKind::PrivateScalarCandidate:
      ++features.privateScalarCandidateCount;
      break;
    case PolyhedralReductionKind::UnknownReduction:
      ++features.unknownReductionCount;
      break;
    case PolyhedralReductionKind::SameMemrefReadWrite:
    case PolyhedralReductionKind::NotReduction:
      break;
    }
  }
}
