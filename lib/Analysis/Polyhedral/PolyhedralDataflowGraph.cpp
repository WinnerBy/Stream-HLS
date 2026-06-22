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

namespace {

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

static int inferMemrefForEdge(const PolyhedralDataflowNode &src,
                              const PolyhedralDataflowNode &dst,
                              PolyhedralDataflowEdgeKind kind) {
  llvm::SmallVector<unsigned, 2> common;
  llvm::ArrayRef<unsigned> lhs =
      kind == PolyhedralDataflowEdgeKind::WAR ? src.readMemrefIds
                                              : src.writeMemrefIds;
  llvm::ArrayRef<unsigned> rhs =
      kind == PolyhedralDataflowEdgeKind::WAR ? dst.writeMemrefIds
                                              : dst.readMemrefIds;
  for (unsigned memrefId : lhs)
    if (llvm::is_contained(rhs, memrefId))
      appendUnique(common, memrefId);
  if (common.size() == 1)
    return static_cast<int>(common.front());
  return -1;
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

static std::string defaultStreamabilityReason(
    const PolyhedralDataflowEdge &edge,
    PolyhedralStreamability streamability) {
  switch (streamability) {
  case PolyhedralStreamability::Streamable:
    return "streamable: complete RAW with valid schedule";
  case PolyhedralStreamability::MaybeStreamable:
    if (edge.kind == PolyhedralDataflowEdgeKind::WAR)
      return "maybe-streamable: WAR is experimental dependence metadata";
    if (edge.kind == PolyhedralDataflowEdgeKind::MemoryReuse &&
        edge.requiresBroadcast)
      return "maybe-streamable: fanout/broadcast memory reuse candidate";
    if (edge.hasGuard)
      return "maybe-streamable: guarded relation converted but FIFO depth unknown";
    if (edge.memrefId < 0)
      return "maybe-streamable: relation complete but memref attribution unknown";
    return "maybe-streamable: candidate requires downstream partition/FIFO analysis";
  case PolyhedralStreamability::NotStreamable:
    if (edge.completeness != "complete")
      return "not-streamable: dependence coverage is not complete";
    if (edge.hasUnsupported)
      return "not-streamable: unresolved WAW hazard or unsupported access";
    return "not-streamable: relation is incomplete or empty";
  case PolyhedralStreamability::Unknown:
    return "unknown: insufficient PDFG information";
  }
  return "unknown: insufficient PDFG information";
}

static PolyhedralDataflowEdge makeEdge(unsigned edgeId, unsigned srcNodeId,
                                       unsigned dstNodeId, int memrefId,
                                       PolyhedralDataflowEdgeKind kind,
                                       llvm::StringRef relation,
                                       llvm::StringRef completeness,
                                       const PolyhedralDataflowGraph &graph,
                                       const PolyhedralScop &scop) {
  PolyhedralDataflowEdge edge;
  edge.edgeId = edgeId;
  edge.srcNodeId = srcNodeId;
  edge.dstNodeId = dstNodeId;
  edge.memrefId = memrefId;
  edge.kind = kind;
  edge.relationText = relation.str();
  edge.completeness = completeness.str();
  edge.estimatedFifoDepth = "unknown";
  edge.producerCount =
      memrefId >= 0 ? nodeProducerCount(graph, memrefId) : 0;
  edge.consumerCount =
      memrefId >= 0 ? nodeConsumerCount(graph, memrefId) : 0;
  edge.requiresBroadcast = edge.consumerCount > 1;

  const PolyhedralDataflowNode *src = findNode(graph, srcNodeId);
  const PolyhedralDataflowNode *dst = findNode(graph, dstNodeId);
  edge.hasGuard = (src && src->hasGuardedAccess) || (dst && dst->hasGuardedAccess);
  edge.hasUnsupported =
      (src && src->hasIncompleteCoverage) || (dst && dst->hasIncompleteCoverage);
  if (memrefId >= 0 && edge.producerCount > 1 &&
      scop.dependences.waw.status != "complete")
    edge.hasUnsupported = true;

  edge.streamability = classifyStreamability(edge, scop);
  edge.streamabilityReason =
      defaultStreamabilityReason(edge, edge.streamability);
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
    graph.warnings.push_back("dependence relation could not be split into PDFG edges");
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

    const PolyhedralDataflowNode *src = findNode(graph, srcId);
    const PolyhedralDataflowNode *dst = findNode(graph, dstId);
    if (!src || !dst) {
      graph.warnings.push_back("dependence references missing PDFG node");
      continue;
    }

    int memrefId = inferMemrefForEdge(*src, *dst, kind);
    graph.edges.push_back(makeEdge(graph.edges.size(), srcId, dstId, memrefId,
                                   kind, segment,
                                   stringifyDependenceCompleteness(dep.completeness),
                                   graph, scop));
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
        graph.edges.push_back(makeEdge(
            graph.edges.size(), readers.front(), readers[i],
            static_cast<int>(memrefId), PolyhedralDataflowEdgeKind::MemoryReuse,
            "input-only shared read/broadcast", "complete", graph, scop));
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
        graph.edges.push_back(makeEdge(
            graph.edges.size(), writer, reader, static_cast<int>(memrefId),
            PolyhedralDataflowEdgeKind::MemoryReuse,
            "same memref producer/consumer footprint candidate", "partial",
            graph, scop));
      }
    }
  }

  for (const auto &entry : writersByMemref) {
    unsigned memrefId = entry.first;
    const auto &writers = entry.second;
    if (writers.size() <= 1)
      continue;
    graph.warnings.push_back("waw-hazard-candidate: memref M" +
                             std::to_string(memrefId) +
                             " has multiple writer nodes but WAW deferred");
  }

  if (scop.dependences.waw.status == "experimental-unavailable")
    graph.warnings.push_back("WAW diagnostics deferred; multi-writer PDFG edges are conservative");
}

static void computeFeatures(PolyhedralDataflowGraph &graph,
                            const PolyhedralScop &scop) {
  PolyhedralDataflowFeatures &features = graph.features;
  features.nodeCount = graph.nodes.size();
  features.edgeCount = graph.edges.size();
  features.memrefCount = scop.memrefs.size();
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

    switch (edge.streamability) {
    case PolyhedralStreamability::Streamable:
      ++features.streamableEdgeCount;
      ++features.estimatedFifoEdgeCount;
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
    const PolyhedralDataflowEdge &edge, const PolyhedralScop &scop) {
  if (!isAvailableText(scop.islScheduleUnionMapText) ||
      scop.islUnionScheduleEntries == 0)
    return PolyhedralStreamability::NotStreamable;

  if (edge.hasUnsupported)
    return PolyhedralStreamability::NotStreamable;

  if (edge.kind == PolyhedralDataflowEdgeKind::RAW) {
    if (edge.completeness != "complete" || !relationNonEmpty(edge.relationText))
      return PolyhedralStreamability::NotStreamable;
    if (edge.srcNodeId == edge.dstNodeId)
      return PolyhedralStreamability::MaybeStreamable;
    if (edge.hasGuard || edge.memrefId < 0)
      return PolyhedralStreamability::MaybeStreamable;
    return PolyhedralStreamability::Streamable;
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
  computeFeatures(graph, scop);
  return graph;
}
