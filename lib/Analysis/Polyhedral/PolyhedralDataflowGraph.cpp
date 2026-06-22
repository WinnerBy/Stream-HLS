#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralStmt.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cctype>
#include <optional>

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyDataflowEdgeKind(
    PolyhedralDataflowEdgeKind kind) {
  switch (kind) {
  case PolyhedralDataflowEdgeKind::RAW:
    return "RAW";
  case PolyhedralDataflowEdgeKind::WAR:
    return "WAR";
  case PolyhedralDataflowEdgeKind::WAW:
    return "WAW";
  case PolyhedralDataflowEdgeKind::MemoryReuse:
    return "memory_reuse";
  case PolyhedralDataflowEdgeKind::Unknown:
    return "unknown";
  }
  return "unknown";
}

const char *mlir::streamhls::polyhedral::stringifyStreamability(
    PolyhedralStreamability streamability) {
  switch (streamability) {
  case PolyhedralStreamability::Streamable:
    return "streamable";
  case PolyhedralStreamability::MaybeStreamable:
    return "maybe_streamable";
  case PolyhedralStreamability::NotStreamable:
    return "not_streamable";
  case PolyhedralStreamability::Unknown:
    return "unknown";
  }
  return "unknown";
}

const char *mlir::streamhls::polyhedral::stringifyEdgeAttributionStatus(
    PolyhedralEdgeAttributionStatus status) {
  switch (status) {
  case PolyhedralEdgeAttributionStatus::Exact:
    return "exact";
  case PolyhedralEdgeAttributionStatus::Ambiguous:
    return "ambiguous";
  case PolyhedralEdgeAttributionStatus::Unattributed:
    return "unattributed";
  case PolyhedralEdgeAttributionStatus::NotApplicable:
    return "not_applicable";
  }
  return "unattributed";
}

const char *mlir::streamhls::polyhedral::stringifyDistanceKind(
    PolyhedralDistanceKind kind) {
  switch (kind) {
  case PolyhedralDistanceKind::SameIteration:
    return "same_iteration";
  case PolyhedralDistanceKind::Constant:
    return "constant";
  case PolyhedralDistanceKind::Symbolic:
    return "symbolic";
  case PolyhedralDistanceKind::Unknown:
    return "unknown";
  case PolyhedralDistanceKind::Unavailable:
    return "unavailable";
  }
  return "unknown";
}

const char *mlir::streamhls::polyhedral::stringifyFifoCandidate(
    PolyhedralFifoCandidate candidate) {
  switch (candidate) {
  case PolyhedralFifoCandidate::Yes:
    return "yes";
  case PolyhedralFifoCandidate::Maybe:
    return "maybe";
  case PolyhedralFifoCandidate::No:
    return "no";
  case PolyhedralFifoCandidate::Unknown:
    return "unknown";
  }
  return "unknown";
}

namespace {

struct EdgeAttributionResult {
  PolyhedralEdgeAttributionStatus status =
      PolyhedralEdgeAttributionStatus::Unattributed;
  llvm::SmallVector<unsigned, 4> attributedMemrefIds;
  llvm::SmallVector<unsigned, 8> producerAccessInstanceIds;
  llvm::SmallVector<unsigned, 8> consumerAccessInstanceIds;
  std::string reason;
};

struct DistanceSummaryResult {
  PolyhedralDistanceKind kind = PolyhedralDistanceKind::Unknown;
  std::string summary;
  std::string scheduleDelta;
};

struct WawHazardSummary {
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> writersByMemref;
  unsigned hazardCandidateCount = 0;
  unsigned multiWriterMemrefCount = 0;

  bool hasUnresolvedHazard(unsigned memrefId) const {
    auto it = writersByMemref.find(memrefId);
    return it != writersByMemref.end() && it->second.size() > 1;
  }
};

static bool isAvailableText(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static bool relationNonEmpty(llvm::StringRef text) {
  if (!isAvailableText(text))
    return false;
  llvm::StringRef trimmed = text.trim();
  return trimmed != "{ }" && trimmed != "{  }";
}

static void appendUnique(llvm::SmallVectorImpl<unsigned> &values,
                         unsigned value) {
  if (!llvm::is_contained(values, value))
    values.push_back(value);
}

static bool vectorsIntersect(llvm::ArrayRef<unsigned> lhs,
                             llvm::ArrayRef<unsigned> rhs) {
  for (unsigned value : lhs)
    if (llvm::is_contained(rhs, value))
      return true;
  return false;
}

static std::string operationName(mlir::Operation *op) {
  if (!op)
    return "<none>";
  return op->getName().getStringRef().str();
}

static std::string buildOpSummary(const PolyhedralStmt &stmt) {
  std::string text;
  llvm::raw_string_ostream os(text);
  if (stmt.internalOps.empty()) {
    os << operationName(stmt.rootOp ? stmt.rootOp : stmt.anchor);
    return os.str();
  }

  os << stmt.internalOps.size() << " ops";
  unsigned shown = 0;
  for (mlir::Operation *op : stmt.internalOps) {
    if (shown++ >= 4) {
      os << " ...";
      break;
    }
    os << " " << operationName(op);
  }
  return os.str();
}

static const PolyhedralDataflowNode *
findNode(const PolyhedralDataflowGraph &graph, unsigned nodeId) {
  for (const PolyhedralDataflowNode &node : graph.nodes)
    if (node.nodeId == nodeId)
      return &node;
  return nullptr;
}

static unsigned nodeProducerCount(const PolyhedralDataflowGraph &graph,
                                  unsigned memrefId) {
  unsigned count = 0;
  for (const PolyhedralDataflowNode &node : graph.nodes)
    if (llvm::is_contained(node.writeMemrefIds, memrefId))
      ++count;
  return count;
}

static unsigned nodeConsumerCount(const PolyhedralDataflowGraph &graph,
                                  unsigned memrefId) {
  unsigned count = 0;
  for (const PolyhedralDataflowNode &node : graph.nodes)
    if (llvm::is_contained(node.readMemrefIds, memrefId))
      ++count;
  return count;
}

static void collectInstancesForStmt(const PolyhedralScop &scop, unsigned stmtId,
                                    AccessKind kind,
                                    llvm::SmallVectorImpl<unsigned> &out) {
  if (stmtId >= scop.statements.size())
    return;
  for (AccessId aid : scop.statements[stmtId].accessInstanceIds) {
    if (aid >= scop.accessInstances.size())
      continue;
    if (scop.accessInstances[aid].kind == kind)
      appendUnique(out, aid);
  }
}

static EdgeAttributionResult attributeRawEdge(const PolyhedralScop &scop,
                                              unsigned srcStmtId,
                                              unsigned dstStmtId) {
  EdgeAttributionResult result;
  llvm::SmallVector<unsigned, 8> srcWrites;
  llvm::SmallVector<unsigned, 8> dstReads;
  collectInstancesForStmt(scop, srcStmtId, AccessKind::MustWrite, srcWrites);
  collectInstancesForStmt(scop, dstStmtId, AccessKind::Read, dstReads);

  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> producersByMemref;
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> consumersByMemref;
  for (unsigned aid : srcWrites) {
    unsigned mid = scop.accessInstances[aid].memrefId;
    appendUnique(producersByMemref[mid], aid);
  }
  for (unsigned aid : dstReads) {
    unsigned mid = scop.accessInstances[aid].memrefId;
    appendUnique(consumersByMemref[mid], aid);
  }

  llvm::SmallVector<unsigned, 4> commonMemrefs;
  for (const auto &entry : producersByMemref) {
    if (consumersByMemref.count(entry.first))
      appendUnique(commonMemrefs, entry.first);
  }

  if (commonMemrefs.empty()) {
    result.status = PolyhedralEdgeAttributionStatus::Unattributed;
    result.reason = "no common memref between src write and dst read instances";
    return result;
  }

  result.attributedMemrefIds = commonMemrefs;
  for (unsigned mid : commonMemrefs) {
    for (unsigned aid : producersByMemref[mid])
      appendUnique(result.producerAccessInstanceIds, aid);
    for (unsigned aid : consumersByMemref[mid])
      appendUnique(result.consumerAccessInstanceIds, aid);
  }

  if (commonMemrefs.size() == 1) {
    result.status = PolyhedralEdgeAttributionStatus::Exact;
    result.reason =
        "unique memref intersection between producer write and consumer read instances";
    return result;
  }

  result.status = PolyhedralEdgeAttributionStatus::Ambiguous;
  result.reason =
      "multiple memref intersections between producer write and consumer read instances";
  return result;
}

static EdgeAttributionResult attributeWarEdge(const PolyhedralScop &scop,
                                              unsigned srcStmtId,
                                              unsigned dstStmtId) {
  EdgeAttributionResult result;
  llvm::SmallVector<unsigned, 8> srcReads;
  llvm::SmallVector<unsigned, 8> dstWrites;
  collectInstancesForStmt(scop, srcStmtId, AccessKind::Read, srcReads);
  collectInstancesForStmt(scop, dstStmtId, AccessKind::MustWrite, dstWrites);

  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> producersByMemref;
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> consumersByMemref;
  for (unsigned aid : srcReads) {
    unsigned mid = scop.accessInstances[aid].memrefId;
    appendUnique(producersByMemref[mid], aid);
  }
  for (unsigned aid : dstWrites) {
    unsigned mid = scop.accessInstances[aid].memrefId;
    appendUnique(consumersByMemref[mid], aid);
  }

  llvm::SmallVector<unsigned, 4> commonMemrefs;
  for (const auto &entry : producersByMemref) {
    if (consumersByMemref.count(entry.first))
      appendUnique(commonMemrefs, entry.first);
  }

  if (commonMemrefs.empty()) {
    result.status = PolyhedralEdgeAttributionStatus::Unattributed;
    result.reason =
        "experimental WAR: no common memref between src read and dst write instances";
    return result;
  }

  result.attributedMemrefIds = commonMemrefs;
  for (unsigned mid : commonMemrefs) {
    for (unsigned aid : producersByMemref[mid])
      appendUnique(result.producerAccessInstanceIds, aid);
    for (unsigned aid : consumersByMemref[mid])
      appendUnique(result.consumerAccessInstanceIds, aid);
  }

  if (commonMemrefs.size() == 1) {
    result.status = PolyhedralEdgeAttributionStatus::Exact;
    result.reason =
        "experimental WAR: unique memref intersection between read and later write instances";
    return result;
  }

  result.status = PolyhedralEdgeAttributionStatus::Ambiguous;
  result.reason =
      "experimental WAR: multiple memref intersections between read and later write instances";
  return result;
}

static void applyAttribution(PolyhedralDataflowEdge &edge,
                             const EdgeAttributionResult &attr) {
  edge.attributionStatus = attr.status;
  edge.attributionReason = attr.reason;
  edge.attributedMemrefIds = attr.attributedMemrefIds;
  edge.producerAccessInstanceIds = attr.producerAccessInstanceIds;
  edge.consumerAccessInstanceIds = attr.consumerAccessInstanceIds;
  if (attr.status == PolyhedralEdgeAttributionStatus::Exact &&
      attr.attributedMemrefIds.size() == 1)
    edge.memrefId = static_cast<int>(attr.attributedMemrefIds.front());
  else
    edge.memrefId = -1;
}

static bool parseStmtIdAt(llvm::StringRef text, size_t start, unsigned &id) {
  size_t pos = text.find('S', start);
  if (pos == llvm::StringRef::npos)
    return false;
  ++pos;
  size_t end = pos;
  while (end < text.size() && std::isdigit(text[end]))
    ++end;
  if (end == pos)
    return false;
  return !text.slice(pos, end).getAsInteger(10, id);
}

static bool parseTuplePair(llvm::StringRef segment, unsigned &src,
                           unsigned &dst) {
  size_t arrow = segment.find("->");
  if (arrow == llvm::StringRef::npos)
    return false;
  return parseStmtIdAt(segment.slice(0, arrow), 0, src) &&
         parseStmtIdAt(segment.slice(arrow + 2, segment.size()), 0, dst);
}

static llvm::SmallVector<std::string, 4>
splitRelationSegments(llvm::StringRef relationText) {
  llvm::SmallVector<std::string, 4> segments;
  llvm::StringRef body = relationText.trim();
  if (body.starts_with("{"))
    body = body.drop_front().trim();
  if (body.ends_with("}"))
    body = body.drop_back().trim();
  llvm::SmallVector<llvm::StringRef, 8> pieces;
  body.split(pieces, ';');
  for (llvm::StringRef piece : pieces) {
    piece = piece.trim();
    if (!piece.empty())
      segments.push_back(("{ " + piece + " }").str());
  }
  return segments;
}

static llvm::StringRef extractDstTuple(llvm::StringRef segment) {
  size_t arrow = segment.find("->");
  if (arrow == llvm::StringRef::npos)
    return segment;
  llvm::StringRef rhs = segment.slice(arrow + 2, segment.size()).trim();
  size_t open = rhs.find('[');
  size_t close = rhs.find(']');
  if (open == llvm::StringRef::npos || close == llvm::StringRef::npos ||
      close <= open)
    return llvm::StringRef();
  return rhs.slice(open + 1, close);
}

static std::optional<int64_t> parseConstantOffset(llvm::StringRef assignment) {
  assignment = assignment.trim();
  size_t eq = assignment.find('=');
  if (eq == llvm::StringRef::npos)
    return std::nullopt;
  llvm::StringRef lhs = assignment.slice(0, eq).trim();
  llvm::StringRef rhs = assignment.slice(eq + 1, assignment.size()).trim();
  if (!lhs.ends_with("'"))
    return std::nullopt;
  llvm::StringRef base = lhs.drop_back().trim();

  if (rhs == base)
    return 0;

  if (rhs.starts_with(base)) {
    llvm::StringRef tail = rhs.drop_front(base.size()).trim();
    if (tail.starts_with("+")) {
      int64_t offset = 0;
      if (!tail.drop_front().trim().getAsInteger(10, offset))
        return offset;
    }
  }

  if (rhs.ends_with(base)) {
    llvm::StringRef head = rhs.drop_back(base.size()).trim();
    if (head.ends_with("+")) {
      int64_t offset = 0;
      if (!head.drop_back().trim().getAsInteger(10, offset))
        return offset;
    }
  }

  return std::nullopt;
}

static DistanceSummaryResult
summarizeDependenceDistance(llvm::StringRef relationText) {
  DistanceSummaryResult result;
  result.kind = PolyhedralDistanceKind::Unknown;
  result.summary = "could not extract affine distance summary";
  result.scheduleDelta = "unknown";

  if (!relationNonEmpty(relationText)) {
    result.kind = PolyhedralDistanceKind::Unavailable;
    result.summary = "empty dependence relation";
    result.scheduleDelta = "unavailable";
    return result;
  }

  llvm::StringRef dstTuple = extractDstTuple(relationText);
  if (dstTuple.empty()) {
    result.summary = "could not parse destination tuple for distance summary";
    return result;
  }

  llvm::SmallVector<llvm::StringRef, 4> assignments;
  dstTuple.split(assignments, ',');
  bool sawAssignment = false;
  bool allSameIteration = true;
  std::optional<int64_t> firstNonZeroOffset;

  for (llvm::StringRef assignment : assignments) {
    assignment = assignment.trim();
    if (!assignment.contains('='))
      continue;
    sawAssignment = true;
    std::optional<int64_t> offset = parseConstantOffset(assignment);
    if (!offset) {
      allSameIteration = false;
      continue;
    }
    if (*offset == 0)
      continue;
    allSameIteration = false;
    if (!firstNonZeroOffset)
      firstNonZeroOffset = *offset;
    else if (*firstNonZeroOffset != *offset) {
      result.kind = PolyhedralDistanceKind::Symbolic;
      result.summary = "mixed constant offsets across dimensions";
      result.scheduleDelta = "symbolic";
      return result;
    }
  }

  if (!sawAssignment) {
    result.summary = "destination tuple has no index equalities";
    return result;
  }

  if (allSameIteration) {
    result.kind = PolyhedralDistanceKind::SameIteration;
    result.summary = "same iteration indices";
    result.scheduleDelta = "lexical order only or same loop iteration";
    return result;
  }

  if (firstNonZeroOffset) {
    result.kind = PolyhedralDistanceKind::Constant;
    result.summary = "+" + std::to_string(*firstNonZeroOffset) + " in dimension 0";
    result.scheduleDelta = "positive_constant";
    return result;
  }

  return result;
}

static WawHazardSummary buildWawHazardSummary(
    const PolyhedralDataflowGraph &graph) {
  WawHazardSummary summary;
  for (const PolyhedralDataflowNode &node : graph.nodes) {
    for (unsigned memrefId : node.writeMemrefIds)
      appendUnique(summary.writersByMemref[memrefId], node.nodeId);
  }
  for (const auto &entry : summary.writersByMemref) {
    if (entry.second.size() > 1) {
      ++summary.multiWriterMemrefCount;
      summary.hazardCandidateCount += entry.second.size();
    }
  }
  return summary;
}

static std::string computeWawDependenceAlternative(const PolyhedralScop &scop) {
  (void)scop;
  return "deferred; schedule-filtered write-write intersection not invoked "
         "(ISL write-as-both-source hang avoided); using multi-writer hazard "
         "candidates in PDFG";
}

static bool edgeHasWawHazard(const PolyhedralDataflowEdge &edge,
                             const WawHazardSummary &hazards) {
  if (edge.memrefId >= 0 && hazards.hasUnresolvedHazard(edge.memrefId))
    return true;
  for (unsigned mid : edge.attributedMemrefIds)
    if (hazards.hasUnresolvedHazard(mid))
      return true;
  return false;
}

static std::string buildStreamabilityReason(
    const PolyhedralDataflowEdge &edge, const PolyhedralScop &scop,
    const PolyhedralDataflowGraph &graph, const WawHazardSummary &hazards) {
  const PolyhedralDataflowNode *src = findNode(graph, edge.srcNodeId);
  (void)findNode(graph, edge.dstNodeId);

  switch (edge.streamability) {
  case PolyhedralStreamability::Streamable: {
    std::string reason = "streamable: complete RAW";
    if (edge.attributionStatus == PolyhedralEdgeAttributionStatus::Exact &&
        edge.memrefId >= 0)
      reason += ", exact memref M" + std::to_string(edge.memrefId);
    if (edge.distanceKind == PolyhedralDistanceKind::SameIteration)
      reason += ", same-iteration schedule";
  else if (edge.distanceKind == PolyhedralDistanceKind::Constant)
      reason += ", constant forward distance";
    return reason;
  }
  case PolyhedralStreamability::MaybeStreamable:
    if (edge.kind == PolyhedralDataflowEdgeKind::WAR)
      return "maybe-streamable: experimental WAR anti-dependence";
    if (edge.attributionStatus == PolyhedralEdgeAttributionStatus::Ambiguous)
      return "maybe-streamable: ambiguous memref attribution";
    if (edge.hasGuard)
      return "maybe-streamable: exact RAW but guarded access requires predicate-aware FIFO";
    if (edge.requiresBroadcast)
      return "maybe-streamable: fanout/broadcast memory reuse candidate";
    if (src && src->isReductionCandidate)
      return "maybe-streamable: reduction candidate on producer/consumer path";
    if (edge.distanceKind == PolyhedralDistanceKind::Unknown &&
        edge.attributionStatus == PolyhedralEdgeAttributionStatus::Exact)
      return "maybe-streamable: exact RAW but distance summary unavailable";
    if (edge.distanceKind == PolyhedralDistanceKind::Constant)
      return "maybe-streamable: constant-distance RAW requires conservative FIFO depth";
    return "maybe-streamable: candidate requires downstream partition/FIFO analysis";
  case PolyhedralStreamability::NotStreamable:
    if (edge.completeness != "complete")
      return "not-streamable: dependence coverage is not complete";
    if (edge.attributionStatus == PolyhedralEdgeAttributionStatus::Unattributed)
      return "not-streamable: RAW edge unattributed to a memref";
    if (edgeHasWawHazard(edge, hazards)) {
      if (edge.memrefId >= 0)
        return "not-streamable: unresolved multi-writer WAW hazard on M" +
               std::to_string(edge.memrefId);
      return "not-streamable: unresolved multi-writer WAW hazard on attributed memref";
    }
    if (edge.hasUnsupported)
      return "not-streamable: unsupported locals/mod or incomplete coverage";
    if (edge.kind == PolyhedralDataflowEdgeKind::WAW)
      return "not-streamable: WAW hazard edge";
    if (!isAvailableText(scop.islScheduleUnionMapText) ||
        scop.islUnionScheduleEntries == 0)
      return "not-streamable: missing schedule map";
    return "not-streamable: relation is incomplete or empty";
  case PolyhedralStreamability::Unknown:
    if (edge.kind == PolyhedralDataflowEdgeKind::MemoryReuse)
      return "unknown: memory reuse without dependence distance";
    return "unknown: insufficient PDFG information";
  }
  return "unknown: insufficient PDFG information";
}

static void classifyFifoOpportunity(PolyhedralDataflowEdge &edge,
                                    const PolyhedralScop &scop,
                                    const PolyhedralDataflowGraph &graph,
                                    const WawHazardSummary &hazards) {
  auto setFifo = [&](PolyhedralFifoCandidate candidate,
                     llvm::StringRef depth, llvm::StringRef reason) {
    edge.fifoCandidate = candidate;
    edge.estimatedFifoDepth = depth.str();
    edge.fifoReason = reason.str();
  };

  if (edge.kind == PolyhedralDataflowEdgeKind::WAR) {
    setFifo(PolyhedralFifoCandidate::No, "unknown",
            "anti-dependence WAR edge is not a FIFO producer-consumer channel");
    return;
  }
  if (edge.kind == PolyhedralDataflowEdgeKind::WAW) {
    setFifo(PolyhedralFifoCandidate::No, "unknown",
            "WAW hazard edge is not streamable via FIFO");
    return;
  }
  if (edge.kind == PolyhedralDataflowEdgeKind::MemoryReuse) {
    if (edge.requiresBroadcast)
      setFifo(PolyhedralFifoCandidate::Maybe, "unknown",
              "fanout/broadcast memory reuse requires multi-consumer FIFO planning");
    else
      setFifo(PolyhedralFifoCandidate::Unknown, "unknown",
              "memory reuse without dependence distance");
    return;
  }
  if (edge.kind != PolyhedralDataflowEdgeKind::RAW) {
    setFifo(PolyhedralFifoCandidate::Unknown, "unknown", "unknown edge kind");
    return;
  }

  if (edge.attributionStatus == PolyhedralEdgeAttributionStatus::Unattributed) {
    setFifo(PolyhedralFifoCandidate::No, "unknown",
            "RAW edge unattributed to a memref");
    return;
  }
  if (edge.attributionStatus == PolyhedralEdgeAttributionStatus::Ambiguous) {
    setFifo(PolyhedralFifoCandidate::Maybe, "unknown",
            "ambiguous memref attribution");
    return;
  }

  if (edgeHasWawHazard(edge, hazards)) {
    setFifo(PolyhedralFifoCandidate::No, "unknown",
            "unresolved multi-writer WAW hazard on same memref");
    return;
  }

  if (edge.completeness != "complete") {
    setFifo(PolyhedralFifoCandidate::No, "unknown",
            "incomplete dependence coverage");
    return;
  }

  const PolyhedralDataflowNode *src = findNode(graph, edge.srcNodeId);
  if (src && src->isReductionCandidate && edge.srcNodeId == edge.dstNodeId) {
    setFifo(PolyhedralFifoCandidate::Maybe, "unknown",
            "reduction candidate self-edge requires accumulator semantics");
    return;
  }

  if (edge.streamability == PolyhedralStreamability::NotStreamable) {
    setFifo(PolyhedralFifoCandidate::No, "unknown", edge.streamabilityReason);
    return;
  }

  if (edge.hasGuard) {
    setFifo(PolyhedralFifoCandidate::Maybe, "unknown",
            "guarded access converted but FIFO depth requires predicate-aware planning");
    return;
  }

  if (edge.requiresBroadcast) {
    setFifo(PolyhedralFifoCandidate::Maybe, "unknown",
            "fanout/broadcast requires multi-consumer FIFO planning");
    return;
  }

  if (edge.distanceKind == PolyhedralDistanceKind::SameIteration &&
      edge.attributionStatus == PolyhedralEdgeAttributionStatus::Exact &&
      edge.streamability == PolyhedralStreamability::Streamable) {
    setFifo(PolyhedralFifoCandidate::Yes, "1",
            "complete RAW with exact memref and same-iteration distance "
            "(distance source=text_fallback; depth=1 heuristic)");
    return;
  }

  if (edge.distanceKind == PolyhedralDistanceKind::Constant) {
    setFifo(PolyhedralFifoCandidate::Maybe, edge.distanceSummary,
            "constant-distance RAW; depth estimate conservative");
    return;
  }

  if (src && src->isReductionCandidate) {
    setFifo(PolyhedralFifoCandidate::Maybe, "unknown",
            "reduction candidate on producer path");
    return;
  }

  if (edge.streamability == PolyhedralStreamability::Streamable ||
      edge.streamability == PolyhedralStreamability::MaybeStreamable) {
    setFifo(PolyhedralFifoCandidate::Maybe, "unknown",
            "streamable RAW but distance summary unknown");
    return;
  }

  (void)scop;
  setFifo(PolyhedralFifoCandidate::Unknown, "unknown",
          "insufficient FIFO classification inputs");
}

static void finalizeEdge(PolyhedralDataflowEdge &edge,
                         const PolyhedralScop &scop,
                         const PolyhedralDataflowGraph &graph,
                         const WawHazardSummary &hazards) {
  DistanceSummaryResult distance = summarizeDependenceDistance(edge.relationText);
  edge.distanceKind = distance.kind;
  edge.distanceSummary = distance.summary;
  edge.scheduleDeltaSummary = distance.scheduleDelta;
  edge.distanceSource =
      relationNonEmpty(edge.relationText) ? "text_fallback" : "unknown";

  if (edgeHasWawHazard(edge, hazards))
    edge.hasUnsupported = true;

  edge.streamability = classifyStreamability(edge, scop, graph);
  edge.streamabilityReason =
      buildStreamabilityReason(edge, scop, graph, hazards);
  classifyFifoOpportunity(edge, scop, graph, hazards);
}

static PolyhedralDataflowEdge makeEdgeShell(unsigned edgeId, unsigned srcNodeId,
                                            unsigned dstNodeId,
                                            PolyhedralDataflowEdgeKind kind,
                                            llvm::StringRef relation,
                                            llvm::StringRef completeness,
                                            const PolyhedralDataflowGraph &graph) {
  PolyhedralDataflowEdge edge;
  edge.edgeId = edgeId;
  edge.srcNodeId = srcNodeId;
  edge.dstNodeId = dstNodeId;
  edge.memrefId = -1;
  edge.kind = kind;
  edge.relationText = relation.str();
  edge.completeness = completeness.str();
  edge.estimatedFifoDepth = "unknown";

  const PolyhedralDataflowNode *src = findNode(graph, srcNodeId);
  const PolyhedralDataflowNode *dst = findNode(graph, dstNodeId);
  edge.hasGuard =
      (src && src->hasGuardedAccess) || (dst && dst->hasGuardedAccess);
  edge.hasUnsupported =
      (src && src->hasIncompleteCoverage) || (dst && dst->hasIncompleteCoverage);
  return edge;
}

static void addDependenceEdges(PolyhedralDataflowGraph &graph,
                               const PolyhedralScop &scop,
                               const PolyhedralDependenceResult &dep,
                               PolyhedralDataflowEdgeKind kind) {
  if (!relationNonEmpty(dep.relationText))
    return;

  auto segments = splitRelationSegments(dep.relationText);
  if (segments.empty()) {
    graph.warnings.push_back(
        "dependence relation could not be split into PDFG edges");
    return;
  }

  llvm::DenseSet<uint64_t> seenPairs;
  for (const std::string &segment : segments) {
    unsigned srcId = 0;
    unsigned dstId = 0;
    if (!parseTuplePair(segment, srcId, dstId)) {
      graph.warnings.push_back("could not parse dependence tuple names: " +
                               segment);
      continue;
    }
    uint64_t pairKey = (static_cast<uint64_t>(srcId) << 32) | dstId;
    if (seenPairs.contains(pairKey))
      continue;
    seenPairs.insert(pairKey);

    if (!findNode(graph, srcId) || !findNode(graph, dstId)) {
      graph.warnings.push_back("dependence references missing PDFG node");
      continue;
    }

    PolyhedralDataflowEdge edge =
        makeEdgeShell(graph.edges.size(), srcId, dstId, kind, segment,
                      stringifyDependenceCompleteness(dep.completeness), graph);

    if (kind == PolyhedralDataflowEdgeKind::RAW)
      applyAttribution(edge, attributeRawEdge(scop, srcId, dstId));
    else if (kind == PolyhedralDataflowEdgeKind::WAR)
      applyAttribution(edge, attributeWarEdge(scop, srcId, dstId));
    else
      edge.attributionStatus = PolyhedralEdgeAttributionStatus::NotApplicable;

    if (edge.memrefId >= 0) {
      edge.producerCount = nodeProducerCount(graph, edge.memrefId);
      edge.consumerCount = nodeConsumerCount(graph, edge.memrefId);
      edge.requiresBroadcast = edge.consumerCount > 1;
    }

    graph.edges.push_back(std::move(edge));
  }
}

static bool hasEdge(const PolyhedralDataflowGraph &graph, unsigned src,
                    unsigned dst, int memrefId,
                    PolyhedralDataflowEdgeKind kind) {
  for (const PolyhedralDataflowEdge &edge : graph.edges)
    if (edge.srcNodeId == src && edge.dstNodeId == dst &&
        edge.memrefId == memrefId && edge.kind == kind)
      return true;
  return false;
}

static void addMemoryReuseEdges(PolyhedralDataflowGraph &graph,
                                const PolyhedralScop &scop) {
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> readersByMemref;
  llvm::DenseMap<unsigned, llvm::SmallVector<unsigned, 4>> writersByMemref;

  for (const PolyhedralDataflowNode &node : graph.nodes) {
    for (unsigned memrefId : node.readMemrefIds)
      appendUnique(readersByMemref[memrefId], node.nodeId);
    for (unsigned memrefId : node.writeMemrefIds)
      appendUnique(writersByMemref[memrefId], node.nodeId);
  }

  for (const auto &entry : readersByMemref) {
    unsigned memrefId = entry.first;
    const auto &readers = entry.second;
    const auto &writers = writersByMemref[memrefId];

    if (writers.empty() && readers.size() > 1) {
      for (unsigned i = 1; i < readers.size(); ++i) {
        PolyhedralDataflowEdge edge = makeEdgeShell(
            graph.edges.size(), readers.front(), readers[i],
            PolyhedralDataflowEdgeKind::MemoryReuse,
            "input-only shared read/broadcast", "complete", graph);
        edge.memrefId = static_cast<int>(memrefId);
        edge.attributedMemrefIds.push_back(memrefId);
        edge.attributionStatus = PolyhedralEdgeAttributionStatus::NotApplicable;
        edge.attributionReason = "memory reuse / fanout edge";
        edge.producerCount = nodeProducerCount(graph, memrefId);
        edge.consumerCount = nodeConsumerCount(graph, memrefId);
        edge.requiresBroadcast = edge.consumerCount > 1;
        graph.edges.push_back(std::move(edge));
      }
      continue;
    }

    for (unsigned writer : writers) {
      for (unsigned reader : readers) {
        if (writer == reader)
          continue;
        if (hasEdge(graph, writer, reader, static_cast<int>(memrefId),
                    PolyhedralDataflowEdgeKind::RAW))
          continue;
        PolyhedralDataflowEdge edge = makeEdgeShell(
            graph.edges.size(), writer, reader,
            PolyhedralDataflowEdgeKind::MemoryReuse,
            "same memref producer/consumer footprint candidate", "partial",
            graph);
        edge.memrefId = static_cast<int>(memrefId);
        edge.attributedMemrefIds.push_back(memrefId);
        edge.attributionStatus = PolyhedralEdgeAttributionStatus::NotApplicable;
        edge.attributionReason = "memory reuse footprint candidate";
        edge.producerCount = nodeProducerCount(graph, memrefId);
        edge.consumerCount = nodeConsumerCount(graph, memrefId);
        edge.requiresBroadcast = edge.consumerCount > 1;
        graph.edges.push_back(std::move(edge));
      }
    }
  }

  (void)scop;
}

static void recordWawHazardWarnings(PolyhedralDataflowGraph &graph,
                                      const WawHazardSummary &hazards) {
  for (const auto &entry : hazards.writersByMemref) {
    if (entry.second.size() <= 1)
      continue;
    graph.warnings.push_back(
        "waw-hazard-candidate: memref M" + std::to_string(entry.first) +
        " writer_nodes=" + std::to_string(entry.second.size()));
  }
}

static void computeFeatures(PolyhedralDataflowGraph &graph,
                            const PolyhedralScop &scop,
                            const WawHazardSummary &hazards) {
  PolyhedralDataflowFeatures &features = graph.features;
  features.nodeCount = graph.nodes.size();
  features.edgeCount = graph.edges.size();
  features.memrefCount = scop.memrefs.size();
  features.wawHazardCandidateCount = hazards.hazardCandidateCount;
  features.multiWriterMemrefCount = hazards.multiWriterMemrefCount;
  features.coverageComplete = scop.coverage.skippedInstances == 0 &&
                              scop.islUnionSkipped == 0;

  llvm::DenseMap<unsigned, bool> hasReaders;
  llvm::DenseMap<unsigned, bool> hasWriters;

  for (const PolyhedralDataflowNode &node : graph.nodes) {
    features.maxLoopDepth = std::max(features.maxLoopDepth, node.loopDepth);
    if (node.isReductionCandidate)
      ++features.reductionCandidateCount;
    if (node.hasGuardedAccess)
      ++features.guardedNodeCount;
    if (node.hasSymbolicBounds)
      ++features.symbolicNodeCount;
    for (unsigned memrefId : node.readMemrefIds)
      hasReaders[memrefId] = true;
    for (unsigned memrefId : node.writeMemrefIds)
      hasWriters[memrefId] = true;
  }

  for (unsigned memrefId = 0; memrefId < scop.memrefs.size(); ++memrefId) {
    bool read = hasReaders[memrefId];
    bool write = hasWriters[memrefId];
    if (read && write)
      ++features.tempMemrefCount;
    else if (read)
      ++features.inputMemrefCount;
    else if (write)
      ++features.outputMemrefCount;
  }

  for (const PolyhedralDataflowEdge &edge : graph.edges) {
    switch (edge.kind) {
    case PolyhedralDataflowEdgeKind::RAW:
      ++features.rawEdgeCount;
      break;
    case PolyhedralDataflowEdgeKind::WAR:
      ++features.warEdgeCount;
      break;
    case PolyhedralDataflowEdgeKind::WAW:
      ++features.wawEdgeCount;
      break;
    case PolyhedralDataflowEdgeKind::MemoryReuse:
      ++features.memoryReuseEdgeCount;
      break;
    case PolyhedralDataflowEdgeKind::Unknown:
      break;
    }

    switch (edge.attributionStatus) {
    case PolyhedralEdgeAttributionStatus::Exact:
      ++features.exactAttributedEdgeCount;
      break;
    case PolyhedralEdgeAttributionStatus::Ambiguous:
      ++features.ambiguousAttributedEdgeCount;
      break;
    case PolyhedralEdgeAttributionStatus::Unattributed:
      ++features.unattributedEdgeCount;
      break;
    case PolyhedralEdgeAttributionStatus::NotApplicable:
      break;
    }

    switch (edge.fifoCandidate) {
    case PolyhedralFifoCandidate::Yes:
      ++features.fifoCandidateCount;
      ++features.estimatedFifoEdgeCount;
      break;
    case PolyhedralFifoCandidate::Maybe:
      ++features.maybeFifoCandidateCount;
      break;
    case PolyhedralFifoCandidate::No:
      ++features.nonFifoCandidateCount;
      break;
    case PolyhedralFifoCandidate::Unknown:
      break;
    }

    switch (edge.streamability) {
    case PolyhedralStreamability::Streamable:
      ++features.streamableEdgeCount;
      break;
    case PolyhedralStreamability::MaybeStreamable:
      ++features.maybeStreamableEdgeCount;
      break;
    case PolyhedralStreamability::NotStreamable:
      ++features.nonStreamableEdgeCount;
      break;
    case PolyhedralStreamability::Unknown:
      ++features.unknownStreamabilityEdgeCount;
      break;
    }

    if (edge.requiresBroadcast)
      ++features.fanoutEdgeCount;
  }

  for (const auto &entry : scop.coverage.unsupportedReasonHistogram)
    features.unsupportedReasonHistogram[entry.first] = entry.second;
}

} // namespace

PolyhedralStreamability
mlir::streamhls::polyhedral::classifyStreamability(
    const PolyhedralDataflowEdge &edge, const PolyhedralScop &scop,
    const PolyhedralDataflowGraph &graph) {
  WawHazardSummary hazards = buildWawHazardSummary(graph);

  if (!isAvailableText(scop.islScheduleUnionMapText) ||
      scop.islUnionScheduleEntries == 0)
    return PolyhedralStreamability::NotStreamable;

  if (edge.hasUnsupported || edgeHasWawHazard(edge, hazards))
    return PolyhedralStreamability::NotStreamable;

  if (edge.kind == PolyhedralDataflowEdgeKind::RAW) {
    if (edge.completeness != "complete" || !relationNonEmpty(edge.relationText))
      return PolyhedralStreamability::NotStreamable;
    if (edge.attributionStatus == PolyhedralEdgeAttributionStatus::Unattributed)
      return PolyhedralStreamability::NotStreamable;
    if (edge.attributionStatus == PolyhedralEdgeAttributionStatus::Ambiguous)
      return PolyhedralStreamability::MaybeStreamable;

    const PolyhedralDataflowNode *src = findNode(graph, edge.srcNodeId);
    if (src && src->isReductionCandidate && edge.srcNodeId == edge.dstNodeId)
      return PolyhedralStreamability::MaybeStreamable;
    if (edge.hasGuard)
      return PolyhedralStreamability::MaybeStreamable;
    if (edge.distanceKind == PolyhedralDistanceKind::SameIteration &&
        edge.attributionStatus == PolyhedralEdgeAttributionStatus::Exact)
      return PolyhedralStreamability::Streamable;
    if (edge.attributionStatus == PolyhedralEdgeAttributionStatus::Exact)
      return PolyhedralStreamability::MaybeStreamable;
    return PolyhedralStreamability::MaybeStreamable;
  }

  if (edge.kind == PolyhedralDataflowEdgeKind::WAR)
    return PolyhedralStreamability::MaybeStreamable;

  if (edge.kind == PolyhedralDataflowEdgeKind::WAW)
    return PolyhedralStreamability::NotStreamable;

  if (edge.kind == PolyhedralDataflowEdgeKind::MemoryReuse)
    return edge.requiresBroadcast ? PolyhedralStreamability::MaybeStreamable
                                  : PolyhedralStreamability::Unknown;

  return PolyhedralStreamability::Unknown;
}

PolyhedralDataflowGraph
mlir::streamhls::polyhedral::buildPolyhedralDataflowGraph(
    const PolyhedralScop &scop) {
  PolyhedralDataflowGraph graph;
  graph.enabled = true;

  for (const PolyhedralStmt &stmt : scop.statements) {
    PolyhedralDataflowNode node;
    node.nodeId = stmt.stmtId;
    node.stmtIds.push_back(stmt.stmtId);
    node.loopDepth = stmt.loopBand.size();
    node.domainSummary = stmt.islDomainText.empty() ? stmt.domainText
                                                    : stmt.islDomainText;
    node.scheduleSummary = stmt.islScheduleText.empty() ? stmt.scheduleText
                                                        : stmt.islScheduleText;
    node.opSummary = buildOpSummary(stmt);

    for (AccessId accessId : stmt.accessInstanceIds) {
      if (accessId >= scop.accessInstances.size()) {
        node.hasIncompleteCoverage = true;
        continue;
      }
      const PolyhedralAccess &access = scop.accessInstances[accessId];
      if (access.kind == AccessKind::Read)
        appendUnique(node.readMemrefIds, access.memrefId);
      else if (access.kind == AccessKind::MustWrite)
        appendUnique(node.writeMemrefIds, access.memrefId);
      if (access.guardKind != GuardKind::None)
        node.hasGuardedAccess = true;
      if (!access.symbolNames.empty())
        node.hasSymbolicBounds = true;
      if (!isAvailableText(access.islRelationText))
        node.hasIncompleteCoverage = true;
    }

    if (!isAvailableText(stmt.islDomainText) ||
        !isAvailableText(stmt.islScheduleText))
      node.hasIncompleteCoverage = true;

    if (vectorsIntersect(node.readMemrefIds, node.writeMemrefIds)) {
      node.isReductionCandidate = true;
      for (unsigned memrefId : node.readMemrefIds) {
        if (llvm::is_contained(node.writeMemrefIds, memrefId)) {
          node.reductionReason =
              "same statement reads and writes memref M" +
              std::to_string(memrefId);
          break;
        }
      }
    }

    graph.nodes.push_back(std::move(node));
  }

  WawHazardSummary hazards = buildWawHazardSummary(graph);
  recordWawHazardWarnings(graph, hazards);

  if (!scop.dependences.enabled) {
    graph.warnings.push_back(
        "RAW dependence edges unavailable: compute-deps was not requested");
  } else {
    addDependenceEdges(graph, scop, scop.dependences.raw,
                       PolyhedralDataflowEdgeKind::RAW);
    addDependenceEdges(graph, scop, scop.dependences.war,
                       PolyhedralDataflowEdgeKind::WAR);
    if (scop.dependences.raw.status != "complete" &&
        !scop.dependences.raw.status.empty())
      graph.warnings.push_back("RAW dependence diagnostics incomplete: " +
                               scop.dependences.raw.status);
    if (scop.dependences.war.status == "experimental-unavailable" ||
        scop.dependences.war.status == "partial")
      graph.warnings.push_back("WAR dependence diagnostics are experimental");
  }

  addMemoryReuseEdges(graph, scop);

  for (PolyhedralDataflowEdge &edge : graph.edges)
    finalizeEdge(edge, scop, graph, hazards);

  if (scop.dependences.waw.status == "experimental-unavailable")
    graph.warnings.push_back("waw: status=experimental-unavailable reason=" +
                             computeWawDependenceAlternative(scop));

  computeFeatures(graph, scop, hazards);
  return graph;
}
