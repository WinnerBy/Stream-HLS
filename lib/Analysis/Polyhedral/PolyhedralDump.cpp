#include "streamhls/Analysis/Polyhedral/PolyhedralDump.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceFact.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralAccessFootprint.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDependenceDistance.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralHlsPrep.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralPartition.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralFlowWawDiagnostics.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralIslEvidence.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralEvidenceCore.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralMemoryPlan.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralProducerConsumerProof.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"

using namespace mlir;
using namespace streamhls;
using namespace polyhedral;

namespace {

static void printMemRef(Value memref, llvm::raw_ostream &os) {
  if (!memref) {
    os << "<null>";
    return;
  }
  memref.print(os);
}

static void printOp(Operation *op, llvm::raw_ostream &os) {
  if (!op) {
    os << "<null>";
    return;
  }
  os << op->getName().getStringRef();
}

static void printJsonString(llvm::StringRef value, llvm::raw_ostream &os) {
  os << "\"";
  for (char c : value) {
    unsigned char uc = static_cast<unsigned char>(c);
    if (c == '"' || c == '\\')
      os << '\\' << c;
    else if (c == '\n')
      os << "\\n";
    else if (c == '\r')
      os << "\\r";
    else if (c == '\t')
      os << "\\t";
    else if (uc < 0x20) {
      static const char hex[] = "0123456789abcdef";
      os << "\\u00" << hex[(uc >> 4) & 0xf] << hex[uc & 0xf];
    }
    else
      os << c;
  }
  os << "\"";
}

static void printEvidenceRefsJson(llvm::ArrayRef<PolyhedralEvidenceRef> refs,
                                  llvm::raw_ostream &os) {
  os << "[";
  for (auto pair : llvm::enumerate(refs)) {
    if (pair.index() > 0)
      os << ", ";
    os << "{\"kind\": ";
    printJsonString(pair.value().kind, os);
    os << ", \"id\": " << pair.value().id << "}";
  }
  os << "]";
}

static void printDistanceHuman(const PolyhedralDataflowEdge &edge,
                               llvm::raw_ostream &os) {
  os << "        distance:\n";
  os << "          kind: " << stringifyDistanceKind(edge.distanceKind) << "\n";
  os << "          source: " << edge.distanceSource << "\n";
  os << "          complete_constant: "
     << (edge.distanceIsCompleteConstant ? "true" : "false") << "\n";
  os << "          has_unknown: " << (edge.distanceHasUnknown ? "true" : "false")
     << "\n";
  os << "          isl_backed: " << (edge.distanceIsIslBacked ? "true" : "false")
     << "\n";
  os << "          summary: " << edge.distanceSummary << "\n";
  os << "          schedule_delta: " << edge.scheduleDeltaSummary << "\n";
  if (!edge.distanceReason.empty())
    os << "          reason: " << edge.distanceReason << "\n";
  os << "          vector:\n";
  for (const PolyhedralDistanceComponent &comp : edge.distanceComponents) {
    os << "            - dim: " << comp.dim
       << "\n              kind: "
       << stringifyDistanceComponentKind(comp.kind) << "\n";
    if (comp.kind == PolyhedralDistanceComponentKind::Constant ||
        comp.kind == PolyhedralDistanceComponentKind::Zero)
      os << "              value: " << comp.value << "\n";
    if (!comp.expression.empty())
      os << "              expression: " << comp.expression << "\n";
  }
}

static void printDistanceJson(const PolyhedralDataflowEdge &edge,
                              llvm::raw_ostream &os) {
  os << "\"distance\": {\"kind\": ";
  printJsonString(stringifyDistanceKind(edge.distanceKind), os);
  os << ", \"source\": ";
  printJsonString(edge.distanceSource, os);
  os << ", \"complete_constant\": "
     << (edge.distanceIsCompleteConstant ? "true" : "false")
     << ", \"has_unknown\": " << (edge.distanceHasUnknown ? "true" : "false")
     << ", \"isl_backed\": " << (edge.distanceIsIslBacked ? "true" : "false")
     << ", \"summary\": ";
  printJsonString(edge.distanceSummary, os);
  os << ", \"schedule_delta\": ";
  printJsonString(edge.scheduleDeltaSummary, os);
  os << ", \"reason\": ";
  printJsonString(edge.distanceReason, os);
  os << ", \"vector\": [";
  for (auto pair : llvm::enumerate(edge.distanceComponents)) {
    const PolyhedralDistanceComponent &comp = pair.value();
    if (pair.index())
      os << ", ";
    os << "{\"dim\": " << comp.dim << ", \"kind\": ";
    printJsonString(stringifyDistanceComponentKind(comp.kind), os);
    os << ", \"value\": " << comp.value << ", \"expression\": ";
    printJsonString(comp.expression, os);
    os << ", \"reason\": ";
    printJsonString(comp.reason, os);
    os << "}";
  }
  os << "]}";
}

static void printInternalOps(const PolyhedralStmt &stmt, llvm::raw_ostream &os) {
  os << stmt.internalOps.size();
  for (Operation *op : stmt.internalOps) {
    os << " ";
    printOp(op, os);
  }
}

static void printCoverageHuman(const PolyhedralCoverage &cov,
                               llvm::raw_ostream &os) {
  os << "  coverage:\n";
  os << "    stmt_count: " << cov.stmtCount << "\n";
  os << "    original_access_count: " << cov.originalAccessCount << "\n";
  os << "    access_instance_count: " << cov.accessInstanceCount << "\n";
  os << "    read_instance_count: " << cov.readInstanceCount << "\n";
  os << "    write_instance_count: " << cov.writeInstanceCount << "\n";
  os << "    converted_read_instances: " << cov.convertedReadInstances << "\n";
  os << "    converted_write_instances: " << cov.convertedWriteInstances << "\n";
  os << "    skipped_instances: " << cov.skippedInstances << "\n";
  os << "    guarded_instance_count: " << cov.guardedInstanceCount << "\n";
  os << "    symbolic_instance_count: " << cov.symbolicInstanceCount << "\n";
  os << "    local_unsupported_count: " << cov.localUnsupportedCount << "\n";
  os << "    shared_original_access_count: " << cov.sharedOriginalAccessCount
     << "\n";
  os << "    cloned_instance_count: " << cov.clonedInstanceCount << "\n";
  os << "    unsupported_reasons:";
  if (cov.unsupportedReasonHistogram.empty())
    os << " <none>";
  else {
    for (const auto &entry : cov.unsupportedReasonHistogram)
      os << " " << entry.first << ": " << entry.second;
  }
  os << "\n";
}

static void printCoverageJson(const PolyhedralCoverage &cov,
                              llvm::raw_ostream &os) {
  os << "  \"coverage\": {\n";
  os << "    \"stmt_count\": " << cov.stmtCount << ",\n";
  os << "    \"original_access_count\": " << cov.originalAccessCount << ",\n";
  os << "    \"access_instance_count\": " << cov.accessInstanceCount << ",\n";
  os << "    \"read_instance_count\": " << cov.readInstanceCount << ",\n";
  os << "    \"write_instance_count\": " << cov.writeInstanceCount << ",\n";
  os << "    \"converted_read_instances\": " << cov.convertedReadInstances
     << ",\n";
  os << "    \"converted_write_instances\": " << cov.convertedWriteInstances
     << ",\n";
  os << "    \"skipped_instances\": " << cov.skippedInstances << ",\n";
  os << "    \"guarded_instance_count\": " << cov.guardedInstanceCount
     << ",\n";
  os << "    \"symbolic_instance_count\": " << cov.symbolicInstanceCount
     << ",\n";
  os << "    \"local_unsupported_count\": " << cov.localUnsupportedCount
     << ",\n";
  os << "    \"shared_original_access_count\": "
     << cov.sharedOriginalAccessCount << ",\n";
  os << "    \"cloned_instance_count\": " << cov.clonedInstanceCount
     << ",\n    \"unsupported_reasons\": {";
  for (auto it = cov.unsupportedReasonHistogram.begin();
       it != cov.unsupportedReasonHistogram.end(); ++it) {
    if (it != cov.unsupportedReasonHistogram.begin())
      os << ", ";
    printJsonString(it->first, os);
    os << ": " << it->second;
  }
  os << "}\n  },\n";
}

static void printDependenceResultHuman(llvm::StringRef label,
                                       const PolyhedralDependenceResult &dep,
                                       llvm::raw_ostream &os) {
  os << "    " << label << ":\n";
  os << "      status: " << dep.status << "\n";
  os << "      completeness: "
     << stringifyDependenceCompleteness(dep.completeness) << "\n";
  os << "      relation: " << dep.relationText << "\n";
  os << "      warnings:";
  if (dep.warnings.empty())
    os << " <none>";
  else {
    for (const std::string &warning : dep.warnings)
      os << " " << warning;
  }
  os << "\n";
}

static void printDependenceFactsHuman(llvm::ArrayRef<PolyhedralDependenceFact> facts,
                                      llvm::raw_ostream &os) {
  os << "  dependence_facts:\n";
  if (facts.empty()) {
    os << "    <none>\n";
    return;
  }
  for (const PolyhedralDependenceFact &fact : facts) {
    os << "    - id: " << fact.factId << "\n";
    os << "      kind: " << stringifyDependenceKind(fact.kind) << "\n";
    os << "      src: " << fact.srcStmtId << "\n";
    os << "      dst: " << fact.dstStmtId << "\n";
    os << "      completeness: "
       << stringifyDependenceCompleteness(fact.completeness) << "\n";
    os << "      map_status: "
       << stringifyDependenceFactMapStatus(fact.mapStatus) << "\n";
    os << "      provenance: " << fact.provenance << "\n";
    os << "      relation: " << fact.relationText << "\n";
  }
}

static void printDependenceFactsJson(llvm::ArrayRef<PolyhedralDependenceFact> facts,
                                     llvm::raw_ostream &os) {
  os << "  \"dependence_facts\": [\n";
  for (auto pair : llvm::enumerate(facts)) {
    const PolyhedralDependenceFact &fact = pair.value();
    os << "    {\"id\": " << fact.factId << ", \"kind\": ";
    printJsonString(stringifyDependenceKind(fact.kind), os);
    os << ", \"src\": " << fact.srcStmtId << ", \"dst\": " << fact.dstStmtId
       << ", \"completeness\": ";
    printJsonString(stringifyDependenceCompleteness(fact.completeness), os);
    os << ", \"map_status\": ";
    printJsonString(stringifyDependenceFactMapStatus(fact.mapStatus), os);
    os << ", \"provenance\": ";
    printJsonString(fact.provenance, os);
    os << ", \"relation\": ";
    printJsonString(fact.relationText, os);
    if (!fact.dependenceKindV2.empty()) {
      os << ", \"dependence_kind_v2\": ";
      printJsonString(fact.dependenceKindV2, os);
      os << ", \"dependence_certainty\": ";
      printJsonString(fact.dependenceCertainty, os);
      os << ", \"dependence_source\": ";
      printJsonString(fact.dependenceSource, os);
      os << ", \"live_relation_available\": "
         << (fact.liveRelationAvailable ? "true" : "false");
    }
    os << "}";
    if (pair.index() + 1 != facts.size())
      os << ",";
    os << "\n";
  }
  os << "  ],\n";
}

static void printAccessFootprintsHuman(
    const PolyhedralScop &scop, llvm::raw_ostream &os) {
  os << "  access_footprints:\n";
  if (scop.accessFootprints.empty()) {
    os << "    <none>\n";
    return;
  }
  for (const PolyhedralAccessFootprint &fp : scop.accessFootprints) {
    os << "    - id: " << fp.footprintId << "\n";
    os << "      access_instance: " << fp.accessInstanceId << "\n";
    os << "      stmt: " << fp.stmtId << "\n";
    os << "      memref: M" << fp.memrefId << "\n";
    os << "      kind: " << stringifyFootprintKind(fp.kind) << "\n";
    os << "      status: " << stringifyFootprintStatus(fp.status) << "\n";
    os << "      set: " << fp.footprintText << "\n";
    os << "      reason: " << fp.reason << "\n";
  }

  os << "  footprint_overlaps:\n";
  if (scop.footprintOverlaps.empty()) {
    os << "    <none>\n";
    return;
  }
  for (const PolyhedralFootprintOverlap &overlap : scop.footprintOverlaps) {
    os << "    - id: " << overlap.overlapId << "\n";
    os << "      memref: M" << overlap.memrefId << "\n";
    os << "      lhs: " << overlap.lhsFootprintId << "\n";
    os << "      rhs: " << overlap.rhsFootprintId << "\n";
    os << "      kind: " << stringifyFootprintOverlapKind(overlap.kind) << "\n";
    os << "      reason: " << overlap.reason << "\n";
  }
}

static void printAccessFootprintsJson(const PolyhedralScop &scop,
                                      llvm::raw_ostream &os) {
  os << "  \"access_footprints\": [\n";
  for (auto pair : llvm::enumerate(scop.accessFootprints)) {
    const PolyhedralAccessFootprint &fp = pair.value();
    os << "    {\"id\": " << fp.footprintId << ", \"access_instance\": "
       << fp.accessInstanceId << ", \"stmt\": " << fp.stmtId
       << ", \"memref\": " << fp.memrefId << ", \"kind\": ";
    printJsonString(stringifyFootprintKind(fp.kind), os);
    os << ", \"status\": ";
    printJsonString(stringifyFootprintStatus(fp.status), os);
    os << ", \"set\": ";
    printJsonString(fp.footprintText, os);
    os << ", \"reason\": ";
    printJsonString(fp.reason, os);
    os << "}";
    if (pair.index() + 1 != scop.accessFootprints.size())
      os << ",";
    os << "\n";
  }
  os << "  ],\n";
  os << "  \"footprint_overlaps\": [\n";
  for (auto pair : llvm::enumerate(scop.footprintOverlaps)) {
    const PolyhedralFootprintOverlap &overlap = pair.value();
    os << "    {\"id\": " << overlap.overlapId << ", \"memref\": "
       << overlap.memrefId << ", \"lhs\": " << overlap.lhsFootprintId
       << ", \"rhs\": " << overlap.rhsFootprintId << ", \"kind\": ";
    printJsonString(stringifyFootprintOverlapKind(overlap.kind), os);
    os << ", \"reason\": ";
    printJsonString(overlap.reason, os);
    os << "}";
    if (pair.index() + 1 != scop.footprintOverlaps.size())
      os << ",";
    os << "\n";
  }
  os << "  ],\n";
}

static void printWawDiagnosticsJson(const PolyhedralScop &scop,
                                    bool computeDeps, llvm::raw_ostream &os) {
  os << "  \"waw_diagnostics\": [\n";
  if (computeDeps) {
    for (auto pair : llvm::enumerate(scop.wawDiagnostics)) {
      const PolyhedralWawDiagnostic &diag = pair.value();
      os << "    {\"waw_id\": " << diag.wawId << ", \"src_access\": "
         << diag.srcAccessInstanceId << ", \"dst_access\": "
         << diag.dstAccessInstanceId << ", \"src_stmt\": " << diag.srcStmtId
         << ", \"dst_stmt\": " << diag.dstStmtId << ", \"memref_id\": "
         << diag.memrefId << ", \"status\": ";
      printJsonString(stringifyWawStatus(diag.status), os);
      os << ", \"schedule_filter\": ";
      printJsonString(stringifyWawScheduleFilter(diag.scheduleFilter), os);
      os << ", \"relation\": ";
      printJsonString(diag.relationText, os);
      os << ", \"reason\": ";
      printJsonString(diag.reason, os);
      if (!diag.scheduleSource.empty()) {
        os << ", \"schedule_source\": ";
        printJsonString(diag.scheduleSource, os);
      }
      if (!diag.proofStatus.empty()) {
        os << ", \"proof_status\": ";
        printJsonString(diag.proofStatus, os);
      }
      if (!diag.missingEvidence.empty()) {
        os << ", \"missing_evidence\": ";
        printJsonString(diag.missingEvidence, os);
      }
      if (!diag.proofObligation.empty()) {
        os << ", \"proof_obligation\": ";
        printJsonString(diag.proofObligation, os);
      }
      if (!diag.dependenceKindV2.empty()) {
        os << ", \"dependence_kind_v2\": ";
        printJsonString(diag.dependenceKindV2, os);
        os << ", \"dependence_certainty\": ";
        printJsonString(diag.dependenceCertainty, os);
        os << ", \"dependence_source\": ";
        printJsonString(diag.dependenceSource, os);
        os << ", \"live_relation_available\": "
           << (diag.liveRelationAvailable ? "true" : "false");
      }
      if (!diag.proofStatusV2.empty()) {
        os << ", \"proof_status_v2\": ";
        printJsonString(diag.proofStatusV2, os);
      }
      if (diag.scheduleTrustId >= 0)
        os << ", \"schedule_trust_id\": " << diag.scheduleTrustId;
      if (!diag.evidenceRefs.empty()) {
        os << ", \"evidence_refs\": ";
        printEvidenceRefsJson(diag.evidenceRefs, os);
      }
      os << "}";
      if (pair.index() + 1 != scop.wawDiagnostics.size())
        os << ",";
      os << "\n";
    }
  }
  os << "  ],\n";
  os << "  \"waw_diagnostics_summary\": {\n";
  os << "    \"waw_relation_exists_count\": "
     << (computeDeps ? scop.wawDiagnosticsSummary.wawRelationExistsCount : 0)
     << ",\n    \"waw_relation_empty_count\": "
     << (computeDeps ? scop.wawDiagnosticsSummary.wawRelationEmptyCount : 0)
     << ",\n    \"waw_relation_unknown_count\": "
     << (computeDeps ? scop.wawDiagnosticsSummary.wawRelationUnknownCount : 0)
     << ",\n    \"waw_schedule_filtered_count\": "
     << (computeDeps ? scop.wawDiagnosticsSummary.wawScheduleFilteredCount : 0)
     << ",\n    \"waw_suppressed_by_disjoint_footprint_count\": "
     << (computeDeps
             ? scop.wawDiagnosticsSummary.wawSuppressedByDisjointFootprintCount
             : 0)
     << ",\n    \"nested_guard_converted_count\": "
     << scop.wawDiagnosticsSummary.nestedGuardConvertedCount
     << ",\n    \"symbol_guard_converted_count\": "
     << scop.wawDiagnosticsSummary.symbolGuardConvertedCount
     << ",\n    \"original_schedule_available_count\": "
     << (computeDeps
             ? scop.wawDiagnosticsSummary.originalScheduleAvailableCount
             : 0)
     << ",\n    \"waw_schedule_source_isl_schedule_count\": "
     << (computeDeps
             ? scop.wawDiagnosticsSummary.wawScheduleSourceIslScheduleCount
             : 0)
     << ",\n    \"waw_schedule_source_legacy_count\": "
     << (computeDeps ? scop.wawDiagnosticsSummary.wawScheduleSourceLegacyCount
                     : 0)
     << ",\n    \"waw_resolved_by_original_schedule_count\": "
     << (computeDeps
             ? scop.wawDiagnosticsSummary.wawResolvedByOriginalScheduleCount
             : 0)
     << ",\n    \"waw_same_statement_resolved_count\": "
     << (computeDeps ? scop.wawDiagnosticsSummary.wawSameStatementResolvedCount
                     : 0)
     << ",\n    \"waw_schedule_order_empty_count\": "
     << (computeDeps ? scop.wawDiagnosticsSummary.wawScheduleOrderEmptyCount
                     : 0)
     << ",\n    \"waw_schedule_order_unknown_count\": "
     << (computeDeps ? scop.wawDiagnosticsSummary.wawScheduleOrderUnknownCount
                     : 0)
     << "\n  },\n";
}

static void printFlowWawDiagnosticsJson(const PolyhedralScop &scop,
                                        bool computeDeps, llvm::raw_ostream &os) {
  os << "  \"flow_waw_diagnostics\": [\n";
  if (computeDeps) {
    for (auto pair : llvm::enumerate(scop.flowWawDiagnostics)) {
      const PolyhedralFlowWawDiagnostic &diag = pair.value();
      os << "    {\"flow_waw_id\": " << diag.flowWawId << ", \"status\": ";
      printJsonString(stringifyFlowWawStatus(diag.status), os);
      os << ", \"reason\": ";
      printJsonString(diag.reason, os);
      if (!diag.scheduleSource.empty()) {
        os << ", \"schedule_source\": ";
        printJsonString(diag.scheduleSource, os);
      }
      if (!diag.flowDependenceText.empty()) {
        os << ", \"flow_dependence\": ";
        printJsonString(diag.flowDependenceText, os);
      }
      os << ", \"related_structural_waw_count\": "
         << diag.relatedStructuralWawCount;
      if (diag.relatedStructuralWawId)
        os << ", \"related_structural_waw_id\": " << diag.relatedStructuralWawId;
      if (!diag.evidenceConsistency.empty()) {
        os << ", \"waw_evidence_consistency\": ";
        printJsonString(diag.evidenceConsistency, os);
      }
      if (!diag.dependenceKindV2.empty()) {
        os << ", \"dependence_kind_v2\": ";
        printJsonString(diag.dependenceKindV2, os);
        os << ", \"dependence_certainty\": ";
        printJsonString(diag.dependenceCertainty, os);
        os << ", \"dependence_source\": ";
        printJsonString(diag.dependenceSource, os);
        os << ", \"live_relation_available\": "
           << (diag.liveRelationAvailable ? "true" : "false");
      }
      if (!diag.proofStatusV2.empty()) {
        os << ", \"proof_status_v2\": ";
        printJsonString(diag.proofStatusV2, os);
      }
      if (!diag.evidenceRefs.empty()) {
        os << ", \"evidence_refs\": ";
        printEvidenceRefsJson(diag.evidenceRefs, os);
      }
      os << "}";
      if (pair.index() + 1 != scop.flowWawDiagnostics.size())
        os << ",";
      os << "\n";
    }
  }
  os << "  ],\n";
  os << "  \"flow_waw_summary\": {\n";
  const PolyhedralFlowWawSummary &summary = scop.flowWawSummary;
  os << "    \"enabled\": " << (summary.enabled ? "true" : "false")
     << ",\n    \"attempted_count\": "
     << (computeDeps ? summary.attemptedCount : 0)
     << ",\n    \"proven_exists_count\": "
     << (computeDeps ? summary.provenExistsCount : 0)
     << ",\n    \"proven_empty_count\": "
     << (computeDeps ? summary.provenEmptyCount : 0)
     << ",\n    \"timeout_count\": "
     << (computeDeps ? summary.timeoutCount : 0)
     << ",\n    \"unsupported_count\": "
     << (computeDeps ? summary.unsupportedCount : 0)
     << ",\n    \"skipped_untrusted_schedule_count\": "
     << (computeDeps ? summary.skippedUntrustedScheduleCount : 0)
     << ",\n    \"skipped_complexity_guard_count\": "
     << (computeDeps ? summary.skippedComplexityGuardCount : 0)
     << ",\n    \"disagreement_count\": "
     << (computeDeps ? summary.disagreementCount : 0)
     << ",\n    \"flow_waw_enabled\": "
     << (scop.flowBasedWawEnabled ? "true" : "false")
     << ",\n    \"flow_waw_attempted_count\": "
     << (computeDeps ? summary.attemptedCount : 0)
     << ",\n    \"flow_waw_proven_exists_count\": "
     << (computeDeps ? summary.provenExistsCount : 0)
     << ",\n    \"flow_waw_proven_empty_count\": "
     << (computeDeps ? summary.provenEmptyCount : 0)
     << ",\n    \"flow_waw_timeout_count\": "
     << (computeDeps ? summary.timeoutCount : 0)
     << ",\n    \"flow_waw_unsupported_count\": "
     << (computeDeps ? summary.unsupportedCount : 0)
     << ",\n    \"flow_waw_disagreement_count\": "
     << (computeDeps ? summary.disagreementCount : 0)
     << "\n  },\n";
}

static void printDependencesHuman(const PolyhedralDependenceDiagnostics &deps,
                                  bool computeDeps, llvm::raw_ostream &os) {
  os << "  dependences:\n";
  os << "    enabled: " << (computeDeps ? "true" : "false") << "\n";
  if (!computeDeps)
    return;

  os << "    dependence_coverage:\n";
  os << "      completeness: "
     << stringifyDependenceCompleteness(deps.coverage.completeness) << "\n";
  os << "      reason: " << deps.coverage.reason << "\n";
  os << "      read_instances: " << deps.coverage.readInstances << "\n";
  os << "      converted_read_instances: "
     << deps.coverage.convertedReadInstances << "\n";
  os << "      write_instances: " << deps.coverage.writeInstances << "\n";
  os << "      converted_write_instances: "
     << deps.coverage.convertedWriteInstances << "\n";
  os << "      skipped_instances: " << deps.coverage.skippedInstances << "\n";
  os << "      unsupported_reasons:";
  if (deps.coverage.unsupportedReasons.empty())
    os << " <none>";
  else {
    for (const auto &entry : deps.coverage.unsupportedReasons)
      os << " " << entry.first << ": " << entry.second;
  }
  os << "\n";

  printDependenceResultHuman("raw", deps.raw, os);
  printDependenceResultHuman("war", deps.war, os);
  printDependenceResultHuman("waw", deps.waw, os);
}

static void printDependenceResultJson(llvm::StringRef label,
                                      const PolyhedralDependenceResult &dep,
                                      llvm::raw_ostream &os) {
  os << "    \"" << label << "\": {\n";
  os << "      \"status\": ";
  printJsonString(dep.status, os);
  os << ",\n      \"completeness\": ";
  printJsonString(stringifyDependenceCompleteness(dep.completeness), os);
  os << ",\n      \"relation\": ";
  printJsonString(dep.relationText, os);
  os << ",\n      \"warnings\": [";
  for (auto it = dep.warnings.begin(); it != dep.warnings.end(); ++it) {
    if (it != dep.warnings.begin())
      os << ", ";
    printJsonString(*it, os);
  }
  os << "]\n    }";
}

static void printDependencesJson(const PolyhedralDependenceDiagnostics &deps,
                                 bool computeDeps, llvm::raw_ostream &os) {
  os << "  \"dependences\": {\n";
  os << "    \"enabled\": " << (computeDeps ? "true" : "false");
  if (!computeDeps) {
    os << "\n  },\n";
    return;
  }
  os << ",\n    \"dependence_coverage\": {\n";
  os << "      \"completeness\": ";
  printJsonString(stringifyDependenceCompleteness(deps.coverage.completeness),
                  os);
  os << ",\n      \"reason\": ";
  printJsonString(deps.coverage.reason, os);
  os << ",\n      \"read_instances\": " << deps.coverage.readInstances
     << ",\n      \"converted_read_instances\": "
     << deps.coverage.convertedReadInstances
     << ",\n      \"write_instances\": " << deps.coverage.writeInstances
     << ",\n      \"converted_write_instances\": "
     << deps.coverage.convertedWriteInstances
     << ",\n      \"skipped_instances\": " << deps.coverage.skippedInstances
     << ",\n      \"unsupported_reasons\": {";
  for (auto it = deps.coverage.unsupportedReasons.begin();
       it != deps.coverage.unsupportedReasons.end(); ++it) {
    if (it != deps.coverage.unsupportedReasons.begin())
      os << ", ";
    printJsonString(it->first, os);
    os << ": " << it->second;
  }
  os << "}\n    },\n";
  printDependenceResultJson("raw", deps.raw, os);
  os << ",\n";
  printDependenceResultJson("war", deps.war, os);
  os << ",\n";
  printDependenceResultJson("waw", deps.waw, os);
  os << "\n  },\n";
}

static void printUnsignedList(llvm::ArrayRef<unsigned> values,
                              llvm::raw_ostream &os) {
  for (unsigned value : values)
    os << " " << value;
}

static void printUnsignedListJson(llvm::ArrayRef<unsigned> values,
                                  llvm::raw_ostream &os) {
  for (auto it = values.begin(); it != values.end(); ++it) {
    if (it != values.begin())
      os << ", ";
    os << *it;
  }
}

static void printDataflowGraphHuman(const PolyhedralDataflowGraph &graph,
                                    bool dumpDataflowGraph,
                                    llvm::raw_ostream &os) {
  os << "  polyhedral_dataflow_graph:\n";
  os << "    enabled: " << (dumpDataflowGraph ? "true" : "false") << "\n";
  if (!dumpDataflowGraph)
    return;

  os << "    nodes:\n";
  for (const PolyhedralDataflowNode &node : graph.nodes) {
    os << "      - node_id: " << node.nodeId << "\n";
    os << "        stmt_ids:";
    printUnsignedList(node.stmtIds, os);
    os << "\n        read_memrefs:";
    printUnsignedList(node.readMemrefIds, os);
    os << "\n        write_memrefs:";
    printUnsignedList(node.writeMemrefIds, os);
    os << "\n        loop_depth: " << node.loopDepth << "\n";
    os << "        guarded: " << (node.hasGuardedAccess ? "true" : "false")
       << "\n";
    os << "        symbolic: " << (node.hasSymbolicBounds ? "true" : "false")
       << "\n";
    os << "        incomplete_coverage: "
       << (node.hasIncompleteCoverage ? "true" : "false") << "\n";
    os << "        reduction_candidate: "
       << (node.isReductionCandidate ? "true" : "false") << "\n";
    if (!node.reductionKind.empty())
      os << "        reduction_kind: " << node.reductionKind << "\n";
    if (!node.reductionReason.empty())
      os << "        reduction_reason: " << node.reductionReason << "\n";
    os << "        reduction_ids:";
    printUnsignedList(node.reductionIds, os);
    os << "\n";
    os << "        domain: " << node.domainSummary << "\n";
    os << "        schedule: " << node.scheduleSummary << "\n";
    os << "        op_summary: " << node.opSummary << "\n";
  }

  os << "    edges:\n";
  for (const PolyhedralDataflowEdge &edge : graph.edges) {
    os << "      - edge_id: " << edge.edgeId << "\n";
    os << "        dependence_fact_id: " << edge.dependenceFactId << "\n";
    os << "        src: " << edge.srcNodeId << "\n";
    os << "        dst: " << edge.dstNodeId << "\n";
    os << "        memref: "
       << (edge.memrefId >= 0 ? "M" + std::to_string(edge.memrefId)
                              : "unknown")
       << "\n";
    os << "        kind: " << stringifyDataflowEdgeKind(edge.kind) << "\n";
    os << "        relation: " << edge.relationText << "\n";
    os << "        completeness: " << edge.completeness << "\n";
    os << "        attribution:\n";
    os << "          status: "
       << stringifyEdgeAttributionStatus(edge.attributionStatus) << "\n";
    os << "          memrefs:";
    printUnsignedList(edge.attributedMemrefIds, os);
    os << "\n          producer_access_instances:";
    printUnsignedList(edge.producerAccessInstanceIds, os);
    os << "\n          consumer_access_instances:";
    printUnsignedList(edge.consumerAccessInstanceIds, os);
    os << "\n          reason: " << edge.attributionReason << "\n";
    printDistanceHuman(edge, os);
    os << "        streamability:\n";
    os << "          classification: "
       << stringifyStreamability(edge.streamability) << "\n";
    os << "          reason: " << edge.streamabilityReason << "\n";
    os << "        fifo:\n";
    os << "          candidate: " << stringifyFifoCandidate(edge.fifoCandidate)
       << "\n";
    os << "          estimated_depth: " << edge.estimatedFifoDepth << "\n";
    os << "          reason: " << edge.fifoReason << "\n";
    os << "        producer_count: " << edge.producerCount << "\n";
    os << "        consumer_count: " << edge.consumerCount << "\n";
    os << "        requires_broadcast: "
       << (edge.requiresBroadcast ? "true" : "false") << "\n";
    if (!edge.fanoutFootprintClass.empty())
      os << "        fanout_footprint_class: " << edge.fanoutFootprintClass
         << "\n";
  }

  const PolyhedralDataflowFeatures &features = graph.features;
  os << "    features:\n";
  os << "      node_count: " << features.nodeCount << "\n";
  os << "      edge_count: " << features.edgeCount << "\n";
  os << "      raw_edge_count: " << features.rawEdgeCount << "\n";
  os << "      war_edge_count: " << features.warEdgeCount << "\n";
  os << "      waw_edge_count: " << features.wawEdgeCount << "\n";
  os << "      memory_reuse_edge_count: " << features.memoryReuseEdgeCount
     << "\n";
  os << "      streamable_edge_count: " << features.streamableEdgeCount << "\n";
  os << "      maybe_streamable_edge_count: "
     << features.maybeStreamableEdgeCount << "\n";
  os << "      non_streamable_edge_count: "
     << features.nonStreamableEdgeCount << "\n";
  os << "      unknown_streamability_edge_count: "
     << features.unknownStreamabilityEdgeCount << "\n";
  os << "      memref_count: " << features.memrefCount << "\n";
  os << "      input_memref_count: " << features.inputMemrefCount << "\n";
  os << "      output_memref_count: " << features.outputMemrefCount << "\n";
  os << "      temp_memref_count: " << features.tempMemrefCount << "\n";
  os << "      reduction_candidate_count: "
     << features.reductionCandidateCount << "\n";
  os << "      read_modify_write_count: " << features.readModifyWriteCount
     << "\n";
  os << "      loop_carried_accumulator_count: "
     << features.loopCarriedAccumulatorCount << "\n";
  os << "      init_update_final_candidate_count: "
     << features.initUpdateFinalCandidateCount << "\n";
  os << "      partial_sum_stream_candidate_count: "
     << features.partialSumStreamCandidateCount << "\n";
  os << "      private_scalar_candidate_count: "
     << features.privateScalarCandidateCount << "\n";
  os << "      unknown_reduction_count: "
     << features.unknownReductionCount << "\n";
  os << "      reduction_isolatable_count: "
     << features.reductionIsolatableCount << "\n";
  os << "      reduction_maybe_isolatable_count: "
     << features.reductionMaybeIsolatableCount << "\n";
  os << "      reduction_blocked_count: " << features.reductionBlockedCount
     << "\n";
  os << "      reduction_unknown_legality_count: "
     << features.reductionUnknownLegalityCount << "\n";
  os << "      reduction_waw_blocker_count: "
     << features.reductionWawBlockerCount << "\n";
  os << "      reduction_symbolic_distance_count: "
     << features.reductionSymbolicDistanceCount << "\n";
  os << "      reduction_guarded_update_count: "
     << features.reductionGuardedUpdateCount << "\n";
  os << "      array_banking_candidate_count: "
     << features.arrayBankingCandidateCount << "\n";
  os << "      array_banking_bankable_count: "
     << features.arrayBankingBankableCount << "\n";
  os << "      array_banking_maybe_count: "
     << features.arrayBankingMaybeCount << "\n";
  os << "      array_banking_blocked_count: "
     << features.arrayBankingBlockedCount << "\n";
  os << "      array_banking_unknown_count: "
     << features.arrayBankingUnknownCount << "\n";
  os << "      array_banking_dim_inferred_count: "
     << features.arrayBankingDimInferredCount << "\n";
  os << "      array_banking_waw_blocker_count: "
     << features.arrayBankingWawBlockerCount << "\n";
  os << "      array_banking_guard_blocker_count: "
     << features.arrayBankingGuardBlockerCount << "\n";
  os << "      array_banking_reduction_interaction_count: "
     << features.arrayBankingReductionInteractionCount << "\n";
  os << "      guarded_node_count: " << features.guardedNodeCount << "\n";
  os << "      symbolic_node_count: " << features.symbolicNodeCount << "\n";
  os << "      max_loop_depth: " << features.maxLoopDepth << "\n";
  os << "      coverage_complete: "
     << (features.coverageComplete ? "true" : "false") << "\n";
  os << "      fanout_edge_count: " << features.fanoutEdgeCount << "\n";
  os << "      estimated_fifo_edge_count: "
     << features.estimatedFifoEdgeCount << "\n";
  os << "      exact_attributed_edge_count: "
     << features.exactAttributedEdgeCount << "\n";
  os << "      ambiguous_attributed_edge_count: "
     << features.ambiguousAttributedEdgeCount << "\n";
  os << "      unattributed_edge_count: "
     << features.unattributedEdgeCount << "\n";
  os << "      fifo_candidate_count: " << features.fifoCandidateCount << "\n";
  os << "      maybe_fifo_candidate_count: "
     << features.maybeFifoCandidateCount << "\n";
  os << "      non_fifo_candidate_count: "
     << features.nonFifoCandidateCount << "\n";
  os << "      waw_hazard_candidate_count: "
     << features.wawHazardCandidateCount << "\n";
  os << "      multi_writer_memref_count: "
     << features.multiWriterMemrefCount << "\n";
  os << "      unsupported_reasons:";
  if (features.unsupportedReasonHistogram.empty())
    os << " <none>";
  else {
    for (const auto &entry : features.unsupportedReasonHistogram)
      os << " " << entry.first() << ": " << entry.second;
  }
  os << "\n";

  os << "    warnings:";
  if (graph.warnings.empty())
    os << " <none>";
  else {
    for (const std::string &warning : graph.warnings)
      os << " " << warning;
  }
  os << "\n";
}

static void printDataflowGraphJson(const PolyhedralDataflowGraph &graph,
                                   bool dumpDataflowGraph,
                                   llvm::raw_ostream &os) {
  os << "  \"polyhedral_dataflow_graph\": {\n";
  os << "    \"enabled\": " << (dumpDataflowGraph ? "true" : "false");
  if (!dumpDataflowGraph) {
    os << "\n  },\n";
    return;
  }

  os << ",\n    \"nodes\": [\n";
  for (auto pair : llvm::enumerate(graph.nodes)) {
    const PolyhedralDataflowNode &node = pair.value();
    os << "      {\"node_id\": " << node.nodeId << ", \"stmt_ids\": [";
    printUnsignedListJson(node.stmtIds, os);
    os << "], \"read_memrefs\": [";
    printUnsignedListJson(node.readMemrefIds, os);
    os << "], \"write_memrefs\": [";
    printUnsignedListJson(node.writeMemrefIds, os);
    os << "], \"loop_depth\": " << node.loopDepth
       << ", \"guarded\": " << (node.hasGuardedAccess ? "true" : "false")
       << ", \"symbolic\": " << (node.hasSymbolicBounds ? "true" : "false")
       << ", \"incomplete_coverage\": "
       << (node.hasIncompleteCoverage ? "true" : "false")
       << ", \"reduction_candidate\": "
       << (node.isReductionCandidate ? "true" : "false")
       << ", \"reduction_kind\": ";
    printJsonString(node.reductionKind, os);
    os << ", \"reduction_reason\": ";
    printJsonString(node.reductionReason, os);
    os << ", \"reduction_ids\": [";
    printUnsignedListJson(node.reductionIds, os);
    os << "]";
    os << ", \"domain\": ";
    printJsonString(node.domainSummary, os);
    os << ", \"schedule\": ";
    printJsonString(node.scheduleSummary, os);
    os << ", \"op_summary\": ";
    printJsonString(node.opSummary, os);
    os << "}";
    if (pair.index() + 1 != graph.nodes.size())
      os << ",";
    os << "\n";
  }
  os << "    ],\n    \"edges\": [\n";
  for (auto pair : llvm::enumerate(graph.edges)) {
    const PolyhedralDataflowEdge &edge = pair.value();
    os << "      {\"edge_id\": " << edge.edgeId
       << ", \"dependence_fact_id\": " << edge.dependenceFactId
       << ", \"src\": " << edge.srcNodeId << ", \"dst\": " << edge.dstNodeId
       << ", \"memref\": " << edge.memrefId << ", \"kind\": ";
    printJsonString(stringifyDataflowEdgeKind(edge.kind), os);
    os << ", \"relation\": ";
    printJsonString(edge.relationText, os);
    os << ", \"completeness\": ";
    printJsonString(edge.completeness, os);
    os << ", \"attribution\": {\"status\": ";
    printJsonString(stringifyEdgeAttributionStatus(edge.attributionStatus), os);
    os << ", \"memrefs\": [";
    printUnsignedListJson(edge.attributedMemrefIds, os);
    os << "], \"producer_access_instances\": [";
    printUnsignedListJson(edge.producerAccessInstanceIds, os);
    os << "], \"consumer_access_instances\": [";
    printUnsignedListJson(edge.consumerAccessInstanceIds, os);
    os << "], \"reason\": ";
    printJsonString(edge.attributionReason, os);
    os << "}, ";
    printDistanceJson(edge, os);
    os << ", \"streamability\": {\"classification\": ";
    printJsonString(stringifyStreamability(edge.streamability), os);
    os << ", \"reason\": ";
    printJsonString(edge.streamabilityReason, os);
    os << "}, \"fifo\": {\"candidate\": ";
    printJsonString(stringifyFifoCandidate(edge.fifoCandidate), os);
    os << ", \"estimated_depth\": ";
    printJsonString(edge.estimatedFifoDepth, os);
    os << ", \"reason\": ";
    printJsonString(edge.fifoReason, os);
    os << "}, \"producer_count\": " << edge.producerCount
       << ", \"consumer_count\": " << edge.consumerCount
       << ", \"requires_broadcast\": "
       << (edge.requiresBroadcast ? "true" : "false");
    if (!edge.fanoutFootprintClass.empty()) {
      os << ", \"fanout_footprint_class\": ";
      printJsonString(edge.fanoutFootprintClass, os);
    }
    if (!edge.producerConsumerOrderClass.empty()) {
      os << ", \"producer_consumer_order_class\": ";
      printJsonString(edge.producerConsumerOrderClass, os);
    }
    if (!edge.scheduleSource.empty()) {
      os << ", \"schedule_source\": ";
      printJsonString(edge.scheduleSource, os);
    }
    if (edge.scheduleTrustId >= 0)
      os << ", \"schedule_trust_id\": " << edge.scheduleTrustId;
    os << ", \"live_relation_available\": "
       << (edge.liveRelationAvailable ? "true" : "false");
    if (!edge.proofStatusV2.empty()) {
      os << ", \"proof_status_v2\": ";
      printJsonString(edge.proofStatusV2, os);
    }
    if (!edge.evidenceRefs.empty()) {
      os << ", \"evidence_refs\": ";
      printEvidenceRefsJson(edge.evidenceRefs, os);
    }
    os << "}";
    if (pair.index() + 1 != graph.edges.size())
      os << ",";
    os << "\n";
  }

  const PolyhedralDataflowFeatures &features = graph.features;
  os << "    ],\n    \"features\": {\n";
  os << "      \"node_count\": " << features.nodeCount
     << ",\n      \"edge_count\": " << features.edgeCount
     << ",\n      \"raw_edge_count\": " << features.rawEdgeCount
     << ",\n      \"war_edge_count\": " << features.warEdgeCount
     << ",\n      \"waw_edge_count\": " << features.wawEdgeCount
     << ",\n      \"memory_reuse_edge_count\": "
     << features.memoryReuseEdgeCount
     << ",\n      \"streamable_edge_count\": "
     << features.streamableEdgeCount
     << ",\n      \"maybe_streamable_edge_count\": "
     << features.maybeStreamableEdgeCount
     << ",\n      \"non_streamable_edge_count\": "
     << features.nonStreamableEdgeCount
     << ",\n      \"unknown_streamability_edge_count\": "
     << features.unknownStreamabilityEdgeCount
     << ",\n      \"memref_count\": " << features.memrefCount
     << ",\n      \"input_memref_count\": " << features.inputMemrefCount
     << ",\n      \"output_memref_count\": " << features.outputMemrefCount
     << ",\n      \"temp_memref_count\": " << features.tempMemrefCount
     << ",\n      \"reduction_candidate_count\": "
     << features.reductionCandidateCount
     << ",\n      \"read_modify_write_count\": "
     << features.readModifyWriteCount
     << ",\n      \"loop_carried_accumulator_count\": "
     << features.loopCarriedAccumulatorCount
     << ",\n      \"init_update_final_candidate_count\": "
     << features.initUpdateFinalCandidateCount
     << ",\n      \"partial_sum_stream_candidate_count\": "
     << features.partialSumStreamCandidateCount
     << ",\n      \"private_scalar_candidate_count\": "
     << features.privateScalarCandidateCount
     << ",\n      \"unknown_reduction_count\": "
     << features.unknownReductionCount
     << ",\n      \"reduction_isolatable_count\": "
     << features.reductionIsolatableCount
     << ",\n      \"reduction_maybe_isolatable_count\": "
     << features.reductionMaybeIsolatableCount
     << ",\n      \"reduction_blocked_count\": "
     << features.reductionBlockedCount
     << ",\n      \"reduction_unknown_legality_count\": "
     << features.reductionUnknownLegalityCount
     << ",\n      \"reduction_waw_blocker_count\": "
     << features.reductionWawBlockerCount
     << ",\n      \"reduction_symbolic_distance_count\": "
     << features.reductionSymbolicDistanceCount
     << ",\n      \"reduction_guarded_update_count\": "
     << features.reductionGuardedUpdateCount
     << ",\n      \"array_banking_candidate_count\": "
     << features.arrayBankingCandidateCount
     << ",\n      \"array_banking_bankable_count\": "
     << features.arrayBankingBankableCount
     << ",\n      \"array_banking_maybe_count\": "
     << features.arrayBankingMaybeCount
     << ",\n      \"array_banking_blocked_count\": "
     << features.arrayBankingBlockedCount
     << ",\n      \"array_banking_unknown_count\": "
     << features.arrayBankingUnknownCount
     << ",\n      \"array_banking_dim_inferred_count\": "
     << features.arrayBankingDimInferredCount
     << ",\n      \"array_banking_waw_blocker_count\": "
     << features.arrayBankingWawBlockerCount
     << ",\n      \"array_banking_guard_blocker_count\": "
     << features.arrayBankingGuardBlockerCount
     << ",\n      \"array_banking_reduction_interaction_count\": "
     << features.arrayBankingReductionInteractionCount
     << ",\n      \"guarded_node_count\": " << features.guardedNodeCount
     << ",\n      \"symbolic_node_count\": " << features.symbolicNodeCount
     << ",\n      \"max_loop_depth\": " << features.maxLoopDepth
     << ",\n      \"coverage_complete\": "
     << (features.coverageComplete ? "true" : "false")
     << ",\n      \"fanout_edge_count\": " << features.fanoutEdgeCount
     << ",\n      \"estimated_fifo_edge_count\": "
     << features.estimatedFifoEdgeCount
     << ",\n      \"exact_attributed_edge_count\": "
     << features.exactAttributedEdgeCount
     << ",\n      \"ambiguous_attributed_edge_count\": "
     << features.ambiguousAttributedEdgeCount
     << ",\n      \"unattributed_edge_count\": "
     << features.unattributedEdgeCount
     << ",\n      \"fifo_candidate_count\": "
     << features.fifoCandidateCount
     << ",\n      \"maybe_fifo_candidate_count\": "
     << features.maybeFifoCandidateCount
     << ",\n      \"non_fifo_candidate_count\": "
     << features.nonFifoCandidateCount
     << ",\n      \"waw_hazard_candidate_count\": "
     << features.wawHazardCandidateCount
     << ",\n      \"multi_writer_memref_count\": "
     << features.multiWriterMemrefCount
     << ",\n      \"isl_distance_edge_count\": "
     << features.islDistanceEdgeCount
     << ",\n      \"isl_reparsed_distance_edge_count\": "
     << features.islReparsedDistanceEdgeCount
     << ",\n      \"text_fallback_distance_edge_count\": "
     << features.textFallbackDistanceEdgeCount
     << ",\n      \"complete_constant_distance_edge_count\": "
     << features.completeConstantDistanceEdgeCount
     << ",\n      \"unknown_distance_edge_count\": "
     << features.unknownDistanceEdgeCount
     << ",\n      \"unsupported_reasons\": {";
  for (auto it = features.unsupportedReasonHistogram.begin();
       it != features.unsupportedReasonHistogram.end(); ++it) {
    if (it != features.unsupportedReasonHistogram.begin())
      os << ", ";
    printJsonString(it->first(), os);
    os << ": " << it->second;
  }
  os << "}\n    },\n    \"warnings\": [";
  for (auto it = graph.warnings.begin(); it != graph.warnings.end(); ++it) {
    if (it != graph.warnings.begin())
      os << ", ";
    printJsonString(*it, os);
  }
  os << "]\n  },\n";
}

static void printReductionsHuman(llvm::ArrayRef<PolyhedralReductionCandidate> reductions,
                                   bool dumpDataflowGraph,
                                   llvm::raw_ostream &os) {
  os << "  reductions:\n";
  os << "    enabled: " << (dumpDataflowGraph ? "true" : "false") << "\n";
  if (!dumpDataflowGraph)
    return;

  for (const PolyhedralReductionCandidate &reduction : reductions) {
    os << "    - reduction_id: " << reduction.reductionId << "\n";
    os << "      node_id: " << reduction.nodeId << "\n";
    os << "      stmt_ids:";
    printUnsignedList(reduction.stmtIds, os);
    os << "\n      memref: "
       << (reduction.memrefId >= 0 ? "M" + std::to_string(reduction.memrefId)
                                   : "unknown")
       << "\n";
    os << "      kind: " << stringifyReductionKind(reduction.kind) << "\n";
    os << "      completeness: "
       << stringifyReductionCompleteness(reduction.completeness) << "\n";
    os << "      op_kind: " << stringifyAccumulatorOpKind(reduction.opKind)
       << "\n";
    os << "      read_access_instances:";
    printUnsignedList(reduction.readAccessInstanceIds, os);
    os << "\n      write_access_instances:";
    printUnsignedList(reduction.writeAccessInstanceIds, os);
    os << "\n      dependence_summary: " << reduction.dependenceSummary << "\n";
    os << "      distance_summary: " << reduction.distanceSummary << "\n";
    os << "      update_op_summary: " << reduction.updateOpSummary << "\n";
    os << "      init_summary: " << reduction.initSummary << "\n";
    os << "      final_write_summary: " << reduction.finalWriteSummary << "\n";
    os << "      guarded_final_write: "
       << (reduction.hasGuardedFinalWrite ? "true" : "false") << "\n";
    os << "      waw_hazard: " << (reduction.hasWawHazard ? "true" : "false")
       << "\n";
    os << "      war_hazard: " << (reduction.hasWarHazard ? "true" : "false")
       << "\n";
    os << "      unsupported: "
       << (reduction.hasUnsupported ? "true" : "false") << "\n";
    os << "      reason: " << reduction.reason << "\n";
    os << "      legality_status: "
       << stringifyReductionLegalityStatus(reduction.legalityStatus) << "\n";
    if (!reduction.blockerClass.empty())
      os << "      blocker_class: " << reduction.blockerClass << "\n";
    if (!reduction.accumulatorFootprintClass.empty())
      os << "      accumulator_footprint_class: "
         << reduction.accumulatorFootprintClass << "\n";
    if (!reduction.loopCarriedDistanceClass.empty())
      os << "      loop_carried_distance_class: "
         << reduction.loopCarriedDistanceClass << "\n";
    if (!reduction.guardClass.empty())
      os << "      guard_class: " << reduction.guardClass << "\n";
    os << "      waw_blocker_count: " << reduction.wawBlockerCount << "\n";
    os << "      related_waw_diagnostic_ids:";
    printUnsignedList(reduction.relatedWawDiagnosticIds, os);
    os << "\n      related_dependence_fact_ids:";
    printUnsignedList(reduction.relatedDependenceFactIds, os);
    os << "\n      init_access_instances:";
    printUnsignedList(reduction.initAccessInstanceIds, os);
    os << "\n      update_access_instances:";
    printUnsignedList(reduction.updateAccessInstanceIds, os);
    os << "\n      final_write_access_instances:";
    printUnsignedList(reduction.finalWriteAccessInstanceIds, os);
    os << "\n      legality_reason: " << reduction.legalityReason << "\n";
  }
}

static void printReductionsJson(llvm::ArrayRef<PolyhedralReductionCandidate> reductions,
                                  bool dumpDataflowGraph,
                                  llvm::raw_ostream &os) {
  os << "  \"reductions\": {\n";
  os << "    \"enabled\": " << (dumpDataflowGraph ? "true" : "false");
  if (!dumpDataflowGraph) {
    os << "\n  },\n";
    return;
  }

  os << ",\n    \"candidates\": [\n";
  for (auto pair : llvm::enumerate(reductions)) {
    const PolyhedralReductionCandidate &reduction = pair.value();
    os << "      {\"reduction_id\": " << reduction.reductionId
       << ", \"node_id\": " << reduction.nodeId << ", \"stmt_ids\": [";
    printUnsignedListJson(reduction.stmtIds, os);
    os << "], \"memref\": " << reduction.memrefId << ", \"kind\": ";
    printJsonString(stringifyReductionKind(reduction.kind), os);
    os << ", \"completeness\": ";
    printJsonString(stringifyReductionCompleteness(reduction.completeness), os);
    os << ", \"op_kind\": ";
    printJsonString(stringifyAccumulatorOpKind(reduction.opKind), os);
    os << ", \"read_access_instances\": [";
    printUnsignedListJson(reduction.readAccessInstanceIds, os);
    os << "], \"write_access_instances\": [";
    printUnsignedListJson(reduction.writeAccessInstanceIds, os);
    os << "], \"dependence_summary\": ";
    printJsonString(reduction.dependenceSummary, os);
    os << ", \"distance_summary\": ";
    printJsonString(reduction.distanceSummary, os);
    os << ", \"update_op_summary\": ";
    printJsonString(reduction.updateOpSummary, os);
    os << ", \"init_summary\": ";
    printJsonString(reduction.initSummary, os);
    os << ", \"final_write_summary\": ";
    printJsonString(reduction.finalWriteSummary, os);
    os << ", \"guarded_final_write\": "
       << (reduction.hasGuardedFinalWrite ? "true" : "false")
       << ", \"waw_hazard\": " << (reduction.hasWawHazard ? "true" : "false")
       << ", \"war_hazard\": " << (reduction.hasWarHazard ? "true" : "false")
       << ", \"unsupported\": " << (reduction.hasUnsupported ? "true" : "false")
       << ", \"reason\": ";
    printJsonString(reduction.reason, os);
    os << ", \"legality_status\": ";
    printJsonString(stringifyReductionLegalityStatus(reduction.legalityStatus),
                    os);
    os << ", \"blocker_class\": ";
    printJsonString(reduction.blockerClass, os);
    os << ", \"accumulator_footprint_class\": ";
    printJsonString(reduction.accumulatorFootprintClass, os);
    os << ", \"loop_carried_distance_class\": ";
    printJsonString(reduction.loopCarriedDistanceClass, os);
    os << ", \"guard_class\": ";
    printJsonString(reduction.guardClass, os);
    os << ", \"waw_blocker_count\": " << reduction.wawBlockerCount
       << ", \"related_waw_diagnostic_ids\": [";
    printUnsignedListJson(reduction.relatedWawDiagnosticIds, os);
    os << "], \"related_dependence_fact_ids\": [";
    printUnsignedListJson(reduction.relatedDependenceFactIds, os);
    os << "], \"init_access_instances\": [";
    printUnsignedListJson(reduction.initAccessInstanceIds, os);
    os << "], \"update_access_instances\": [";
    printUnsignedListJson(reduction.updateAccessInstanceIds, os);
    os << "], \"final_write_access_instances\": [";
    printUnsignedListJson(reduction.finalWriteAccessInstanceIds, os);
    os << "], \"legality_reason\": ";
    printJsonString(reduction.legalityReason, os);
    if (!reduction.proofStatusV2.empty()) {
      os << ", \"proof_status_v2\": ";
      printJsonString(reduction.proofStatusV2, os);
    }
    if (!reduction.evidenceRefs.empty()) {
      os << ", \"evidence_refs\": ";
      printEvidenceRefsJson(reduction.evidenceRefs, os);
    }
    os << "}";
    if (pair.index() + 1 != reductions.size())
      os << ",";
    os << "\n";
  }
  os << "    ]\n  },\n";
}

static void printArrayBankingHuman(
    llvm::ArrayRef<PolyhedralArrayBankingDiagnostic> diagnostics,
    bool enabled, llvm::raw_ostream &os) {
  os << "  array_banking_diagnostics:\n";
  os << "    enabled: " << (enabled ? "true" : "false") << "\n";
  if (!enabled)
    return;
  for (const PolyhedralArrayBankingDiagnostic &banking : diagnostics) {
    os << "    - banking_id: " << banking.bankingId << "\n";
    os << "      memref: M" << banking.memrefId << "\n";
    os << "      status: "
       << stringifyBankingLegalityStatus(banking.status) << "\n";
    os << "      suggested_kind: "
       << stringifyBankingPartitionKind(banking.suggestedKind) << "\n";
    os << "      suggested_dim: " << banking.suggestedDim << "\n";
    os << "      read_conflict_class: " << banking.readConflictClass << "\n";
    os << "      write_conflict_class: " << banking.writeConflictClass << "\n";
    os << "      footprint_class: " << banking.footprintClass << "\n";
    os << "      guard_class: " << banking.guardClass << "\n";
    os << "      waw_class: " << banking.wawClass << "\n";
    os << "      reduction_class: " << banking.reductionClass << "\n";
    os << "      blocker_class: " << banking.blockerClass << "\n";
    os << "      related_access_instances:";
    printUnsignedList(banking.relatedAccessInstanceIds, os);
    os << "\n      related_footprint_ids:";
    printUnsignedList(banking.relatedFootprintIds, os);
    os << "\n      related_waw_diagnostic_ids:";
    printUnsignedList(banking.relatedWawDiagnosticIds, os);
    os << "\n      related_reduction_ids:";
    printUnsignedList(banking.relatedReductionIds, os);
    os << "\n      reason: " << banking.reason << "\n";
  }
}

static void printArrayBankingJson(
    llvm::ArrayRef<PolyhedralArrayBankingDiagnostic> diagnostics,
    bool enabled, llvm::raw_ostream &os) {
  os << "  \"array_banking_diagnostics\": {\n";
  os << "    \"enabled\": " << (enabled ? "true" : "false");
  if (!enabled) {
    os << "\n  },\n";
    return;
  }
  os << ",\n    \"candidates\": [\n";
  for (auto pair : llvm::enumerate(diagnostics)) {
    const PolyhedralArrayBankingDiagnostic &banking = pair.value();
    os << "      {\"banking_id\": " << banking.bankingId
       << ", \"memref\": " << banking.memrefId << ", \"status\": ";
    printJsonString(stringifyBankingLegalityStatus(banking.status), os);
    os << ", \"suggested_kind\": ";
    printJsonString(stringifyBankingPartitionKind(banking.suggestedKind), os);
    os << ", \"suggested_dim\": " << banking.suggestedDim
       << ", \"read_conflict_class\": ";
    printJsonString(banking.readConflictClass, os);
    os << ", \"write_conflict_class\": ";
    printJsonString(banking.writeConflictClass, os);
    os << ", \"footprint_class\": ";
    printJsonString(banking.footprintClass, os);
    os << ", \"guard_class\": ";
    printJsonString(banking.guardClass, os);
    os << ", \"waw_class\": ";
    printJsonString(banking.wawClass, os);
    os << ", \"reduction_class\": ";
    printJsonString(banking.reductionClass, os);
    os << ", \"blocker_class\": ";
    printJsonString(banking.blockerClass, os);
    os << ", \"related_access_instances\": [";
    printUnsignedListJson(banking.relatedAccessInstanceIds, os);
    os << "], \"related_footprint_ids\": [";
    printUnsignedListJson(banking.relatedFootprintIds, os);
    os << "], \"related_waw_diagnostic_ids\": [";
    printUnsignedListJson(banking.relatedWawDiagnosticIds, os);
    os << "], \"related_reduction_ids\": [";
    printUnsignedListJson(banking.relatedReductionIds, os);
    os << "], \"reason\": ";
    printJsonString(banking.reason, os);
    if (!banking.proofStatusV2.empty()) {
      os << ", \"proof_status_v2\": ";
      printJsonString(banking.proofStatusV2, os);
    }
    if (!banking.evidenceRefs.empty()) {
      os << ", \"evidence_refs\": ";
      printEvidenceRefsJson(banking.evidenceRefs, os);
    }
    os << "}";
    if (pair.index() + 1 != diagnostics.size())
      os << ",";
    os << "\n";
  }
  os << "    ]\n  },\n";
}

static void printScheduleTrustJson(const PolyhedralScop &scop, bool computeDeps,
                                   llvm::raw_ostream &os) {
  os << "  \"schedule_trust_facts\": [\n";
  if (computeDeps) {
    for (auto pair : llvm::enumerate(scop.scheduleTrustFacts)) {
      const PolyhedralScheduleTrustFact &fact = pair.value();
      os << "    {\"trust_id\": " << fact.trustId << ", \"src_stmt\": "
         << fact.srcStmtId << ", \"dst_stmt\": " << fact.dstStmtId
         << ", \"trust_status\": ";
      printJsonString(fact.trustStatus, os);
      os << ", \"reason\": ";
      printJsonString(fact.reason, os);
      os << ", \"schedule_source\": ";
      printJsonString(fact.scheduleSource, os);
      os << ", \"semantics_class\": ";
      printJsonString(fact.semanticsClass, os);
      os << ", \"relation_available\": "
         << (fact.relationAvailable ? "true" : "false");
      os << "}";
      if (pair.index() + 1 != scop.scheduleTrustFacts.size())
        os << ",";
      os << "\n";
    }
  }
  os << "  ],\n";
  os << "  \"schedule_trust_summary\": {\n";
  os << "    \"pair_trust_fact_count\": "
     << (computeDeps ? scop.scheduleTrustSummary.pairTrustFactCount : 0)
     << ",\n    \"trusted_pair_count\": "
     << (computeDeps ? scop.scheduleTrustSummary.trustedPairCount : 0)
     << ",\n    \"untrusted_pair_count\": "
     << (computeDeps ? scop.scheduleTrustSummary.untrustedPairCount : 0)
     << ",\n    \"unavailable_pair_count\": "
     << (computeDeps ? scop.scheduleTrustSummary.unavailablePairCount : 0)
     << "\n  },\n";
}

static void printProducerConsumerProofsJson(const PolyhedralScop &scop,
                                            bool computeDeps,
                                            llvm::raw_ostream &os) {
  os << "  \"producer_consumer_proofs\": [\n";
  if (computeDeps) {
    for (auto pair : llvm::enumerate(scop.producerConsumerProofs)) {
      const PolyhedralProducerConsumerProof &proof = pair.value();
      os << "    {\"proof_id\": " << proof.proofId << ", \"producer_stmt\": "
         << proof.producerStmtId << ", \"consumer_stmt\": "
         << proof.consumerStmtId << ", \"memref_id\": " << proof.memrefId
         << ", \"memref_name\": ";
      printJsonString(proof.memrefName, os);
      os << ", \"producer_access_ids\": [";
      printUnsignedListJson(proof.producerAccessIds, os);
      os << "], \"consumer_access_ids\": [";
      printUnsignedListJson(proof.consumerAccessIds, os);
      os << "], \"dependence_fact_id\": ";
      if (proof.dependenceFactId)
        os << *proof.dependenceFactId;
      else
        os << "null";
      os << ", \"schedule_trust_id\": ";
      if (proof.scheduleTrustId)
        os << *proof.scheduleTrustId;
      else
        os << "null";
      os << ", \"dependence_relation_available\": "
         << (proof.dependenceRelationAvailable ? "true" : "false")
         << ", \"schedule_order_relation_available\": "
         << (proof.scheduleOrderRelationAvailable ? "true" : "false")
         << ", \"ordered_dependence_relation_available\": "
         << (proof.orderedDependenceRelationAvailable ? "true" : "false");
#if STREAMHLS_ENABLE_POLYHEDRAL
      if (proof.orderedDependenceRelation.isValid()) {
        os << ", \"ordered_dependence_relation\": ";
        printJsonString(proof.orderedDependenceRelation.toString(), os);
      }
#endif
      os << ", \"dependence_kind_v2\": ";
      printJsonString(proof.dependenceKindV2, os);
      os << ", \"dependence_certainty\": ";
      printJsonString(proof.dependenceCertainty, os);
      os << ", \"dependence_source\": ";
      printJsonString(proof.dependenceSource, os);
      os << ", \"schedule_order_status\": ";
      printJsonString(proof.scheduleOrderStatus, os);
      os << ", \"producer_consumer_status\": ";
      printJsonString(proof.producerConsumerStatus, os);
      os << ", \"distance_class\": ";
      printJsonString(proof.distanceClass, os);
      os << ", \"constant_distance\": [";
      for (auto it = proof.constantDistance.begin();
           it != proof.constantDistance.end(); ++it) {
        if (it != proof.constantDistance.begin())
          os << ", ";
        os << *it;
      }
      os << "], \"token_domain_status\": ";
      printJsonString(proof.tokenDomainStatus, os);
      os << ", \"guard_alignment_status\": ";
      printJsonString(proof.guardAlignmentStatus, os);
      os << ", \"fifo_depth_class\": ";
      printJsonString(proof.fifoDepthClass, os);
      os << ", \"waw_blocker_ids\": [";
      printUnsignedListJson(proof.wawBlockerIds, os);
      os << "], \"has_war_blocker\": "
         << (proof.hasWarBlocker ? "true" : "false")
         << ", \"reduction_interaction_ids\": [";
      printUnsignedListJson(proof.reductionInteractionIds, os);
      os << "], \"banking_requirement_ids\": [";
      printUnsignedListJson(proof.bankingRequirementIds, os);
      os << "], \"proof_status_v2\": ";
      printJsonString(proof.proofStatusV2, os);
      os << ", \"evidence_refs\": ";
      printEvidenceRefsJson(proof.evidenceRefs, os);
      os << "}";
      if (pair.index() + 1 != scop.producerConsumerProofs.size())
        os << ",";
      os << "\n";
    }
  }
  os << "  ],\n";
  const PolyhedralProducerConsumerSummary &pcSummary =
      scop.producerConsumerSummary;
  os << "  \"producer_consumer_summary\": {\n";
  os << "    \"proof_count\": " << (computeDeps ? pcSummary.proofCount : 0)
     << ",\n    \"ordered_dependence_count\": "
     << (computeDeps ? pcSummary.orderedDependenceCount : 0)
     << ",\n    \"missing_pair_order_count\": "
     << (computeDeps ? pcSummary.missingPairOrderCount : 0)
     << ",\n    \"blocked_by_waw_count\": "
     << (computeDeps ? pcSummary.blockedByWawCount : 0)
     << ",\n    \"blocked_by_war_count\": "
     << (computeDeps ? pcSummary.blockedByWarCount : 0)
     << ",\n    \"unknown_predicate_count\": "
     << (computeDeps ? pcSummary.unknownPredicateCount : 0)
     << ",\n    \"constant_distance_count\": "
     << (computeDeps ? pcSummary.constantDistanceCount : 0)
     << ",\n    \"symbolic_distance_count\": "
     << (computeDeps ? pcSummary.symbolicDistanceCount : 0)
     << ",\n    \"ready_for_predicate_analysis\": "
     << (computeDeps && pcSummary.readyForPredicateAnalysis ? "true" : "false")
     << ",\n    \"ready_for_hls_stream_plan\": "
     << (computeDeps && pcSummary.readyForHlsStreamPlan ? "true" : "false")
     << ",\n    \"blocking_reasons\": [";
  if (computeDeps) {
    for (auto it = pcSummary.blockingReasons.begin();
         it != pcSummary.blockingReasons.end(); ++it) {
      if (it != pcSummary.blockingReasons.begin())
        os << ", ";
      printJsonString(*it, os);
    }
  }
  os << "]\n  },\n";
}

static void printMemoryPlansJson(const PolyhedralScop &scop, bool computeDeps,
                                 llvm::raw_ostream &os) {
  os << "  \"memory_plans\": [\n";
  if (computeDeps) {
    for (auto pair : llvm::enumerate(scop.memoryPlans)) {
      const PolyhedralMemoryPlan &plan = pair.value();
      os << "    {\"plan_id\": " << plan.planId << ", \"memref_id\": "
         << plan.memrefId << ", \"memref_name\": ";
      printJsonString(plan.memrefName, os);
      os << ", \"footprint_ids\": [";
      printUnsignedListJson(plan.footprintIds, os);
      os << "], \"access_ids\": [";
      printUnsignedListJson(plan.accessIds, os);
      os << "], \"dependence_fact_ids\": [";
      printUnsignedListJson(plan.dependenceFactIds, os);
      os << "], \"waw_blocker_ids\": [";
      printUnsignedListJson(plan.wawBlockerIds, os);
      os << "], \"has_war_blocker\": "
         << (plan.hasWarBlocker ? "true" : "false")
         << ", \"banking_diagnostic_ids\": [";
      printUnsignedListJson(plan.bankingDiagnosticIds, os);
      os << "], \"partition_opportunity_ids\": [";
      printUnsignedListJson(plan.partitionOpportunityIds, os);
      os << "], \"reduction_interaction_ids\": [";
      printUnsignedListJson(plan.reductionInteractionIds, os);
      os << "], \"footprint_status\": ";
      printJsonString(plan.footprintStatus, os);
      os << ", \"banking_status\": ";
      printJsonString(plan.bankingStatus, os);
      os << ", \"partition_status\": ";
      printJsonString(plan.partitionStatus, os);
      os << ", \"reuse_buffer_status\": ";
      printJsonString(plan.reuseBufferStatus, os);
      os << ", \"hazard_status\": ";
      printJsonString(plan.hazardStatus, os);
      os << ", \"memory_plan_status\": ";
      printJsonString(plan.memoryPlanStatus, os);
      os << ", \"proof_status_v2\": ";
      printJsonString(plan.proofStatusV2, os);
      os << ", \"evidence_refs\": ";
      printEvidenceRefsJson(plan.evidenceRefs, os);
      os << "}";
      if (pair.index() + 1 != scop.memoryPlans.size())
        os << ",";
      os << "\n";
    }
  }
  os << "  ],\n";
  const PolyhedralMemoryPlanSummary &mpSummary = scop.memoryPlanSummary;
  os << "  \"memory_plan_summary\": {\n";
  os << "    \"memory_plan_count\": "
     << (computeDeps ? mpSummary.memoryPlanCount : 0)
     << ",\n    \"plans_with_footprints\": "
     << (computeDeps ? mpSummary.plansWithFootprints : 0)
     << ",\n    \"plans_with_banking_diagnostics\": "
     << (computeDeps ? mpSummary.plansWithBankingDiagnostics : 0)
     << ",\n    \"plans_with_partition_candidates\": "
     << (computeDeps ? mpSummary.plansWithPartitionCandidates : 0)
     << ",\n    \"plans_with_hazard_blockers\": "
     << (computeDeps ? mpSummary.plansWithHazardBlockers : 0)
     << ",\n    \"ready_for_hls_memory_plan\": "
     << (computeDeps && mpSummary.readyForHlsMemoryPlan ? "true" : "false")
     << ",\n    \"blocking_reasons\": [";
  if (computeDeps) {
    for (auto it = mpSummary.blockingReasons.begin();
         it != mpSummary.blockingReasons.end(); ++it) {
      if (it != mpSummary.blockingReasons.begin())
        os << ", ";
      printJsonString(*it, os);
    }
  }
  os << "]\n  },\n";
}

static void printEvidenceReadinessJson(const PolyhedralScop &scop,
                                       bool enabled, llvm::raw_ostream &os) {
  const PolyhedralEvidenceReadiness &r = scop.evidenceReadiness;
  os << "  \"polyhedral_evidence_readiness\": {\n";
  os << "    \"live_evidence_core_ready\": "
     << (enabled && r.liveEvidenceCoreReady ? "true" : "false")
     << ",\n    \"schedule_pair_trust_available\": "
     << (enabled && r.schedulePairTrustAvailable ? "true" : "false")
     << ",\n    \"dependence_taxonomy_available\": "
     << (enabled && r.dependenceTaxonomyAvailable ? "true" : "false")
     << ",\n    \"pdfg_edges_with_dependence_fact_count\": "
     << (enabled ? r.pdfgEdgesWithDependenceFactCount : 0)
     << ",\n    \"pdfg_edges_with_schedule_trust_count\": "
     << (enabled ? r.pdfgEdgesWithScheduleTrustCount : 0)
     << ",\n    \"proof_conflict_count\": "
     << (enabled ? r.proofConflictCount : 0)
     << ",\n    \"core_text_fallback_count\": "
     << (enabled ? r.coreTextFallbackCount : 0)
     << ",\n    \"ready_for_pdfg_v2\": "
     << (enabled && r.readyForPdfgV2 ? "true" : "false")
     << ",\n    \"ready_for_schema_graph\": "
     << (enabled && r.readyForSchemaGraph ? "true" : "false")
     << ",\n    \"ready_for_producer_consumer_proof\": "
     << (enabled && r.readyForProducerConsumerProof ? "true" : "false")
     << ",\n    \"ready_for_memory_plan\": "
     << (enabled && r.readyForMemoryPlan ? "true" : "false")
     << ",\n    \"ready_for_hls_emit_bridge\": "
     << (enabled && r.readyForHlsEmitBridge ? "true" : "false")
     << ",\n    \"blocking_reasons\": [";
  if (enabled) {
    for (auto it = r.blockingReasons.begin(); it != r.blockingReasons.end();
         ++it) {
      if (it != r.blockingReasons.begin())
        os << ", ";
      printJsonString(*it, os);
    }
  }
  os << "],\n    \"producer_consumer_blockers\": [";
  if (enabled) {
    for (auto it = r.producerConsumerBlockers.begin();
         it != r.producerConsumerBlockers.end(); ++it) {
      if (it != r.producerConsumerBlockers.begin())
        os << ", ";
      printJsonString(*it, os);
    }
  }
  os << "],\n    \"memory_plan_blockers\": [";
  if (enabled) {
    for (auto it = r.memoryPlanBlockers.begin();
         it != r.memoryPlanBlockers.end(); ++it) {
      if (it != r.memoryPlanBlockers.begin())
        os << ", ";
      printJsonString(*it, os);
    }
  }
  os << "],\n    \"hls_emit_blockers\": [";
  if (enabled) {
    for (auto it = r.hlsEmitBlockers.begin(); it != r.hlsEmitBlockers.end();
         ++it) {
      if (it != r.hlsEmitBlockers.begin())
        os << ", ";
      printJsonString(*it, os);
    }
  }
  os << "]\n  },\n";
}

static void printPartitionOpportunitiesHuman(
    llvm::ArrayRef<PolyhedralPartitionOpportunity> opportunities,
    bool enabled, llvm::raw_ostream &os) {
  os << "  partition_opportunities:\n";
  os << "    enabled: " << (enabled ? "true" : "false") << "\n";
  if (!enabled)
    return;
  for (const PolyhedralPartitionOpportunity &opp : opportunities) {
    os << "    - id: " << opp.opportunityId << "\n";
    os << "      recommendation: "
       << stringifyPartitionRecommendation(opp.recommendation) << "\n";
    os << "      confidence: " << stringifyPartitionConfidence(opp.confidence)
       << "\n";
    os << "      nodes:";
    printUnsignedList(opp.nodeIds, os);
    os << "\n      edges:";
    printUnsignedList(opp.edgeIds, os);
    os << "\n      memrefs:";
    printUnsignedList(opp.memrefIds, os);
    os << "\n      reductions:";
    printUnsignedList(opp.reductionIds, os);
    os << "\n      reason: " << opp.reason << "\n";
    os << "      evidence: " << opp.evidenceSummary << "\n";
    os << "      blocked_by_waw_hazard: "
       << (opp.blockedByWawHazard ? "true" : "false") << "\n";
    os << "      blocked_by_unsupported: "
       << (opp.blockedByUnsupported ? "true" : "false") << "\n";
    os << "      depends_on_experimental_war: "
       << (opp.dependsOnExperimentalWar ? "true" : "false") << "\n";
    os << "      coverage_complete: "
       << (opp.coverageComplete ? "true" : "false") << "\n";
  }
}

static void printDseFeaturesHuman(const PolyhedralDseFeatures &features,
                                  bool enabled, llvm::raw_ostream &os) {
  os << "  polyhedral_dse_features:\n";
  os << "    enabled: " << (enabled ? "true" : "false") << "\n";
  if (!enabled)
    return;
  os << "    kernel: " << features.kernel << "\n";
  os << "    source_kind: " << features.sourceKind << "\n";
  os << "    validation_mode: " << features.validationMode << "\n";
  os << "    coverage_complete: "
     << (features.coverageComplete ? "true" : "false") << "\n";
  os << "    stmt_count: " << features.stmtCount << "\n";
  os << "    original_access_count: " << features.originalAccessCount << "\n";
  os << "    access_instance_count: " << features.accessInstanceCount << "\n";
  os << "    node_count: " << features.nodeCount << "\n";
  os << "    edge_count: " << features.edgeCount << "\n";
  os << "    exact_attributed_edge_count: "
     << features.exactAttributedEdgeCount << "\n";
  os << "    ambiguous_attributed_edge_count: "
     << features.ambiguousAttributedEdgeCount << "\n";
  os << "    unattributed_edge_count: " << features.unattributedEdgeCount
     << "\n";
  os << "    fifo_candidate_count: " << features.fifoCandidateCount << "\n";
  os << "    maybe_fifo_candidate_count: "
     << features.maybeFifoCandidateCount << "\n";
  os << "    non_fifo_candidate_count: " << features.nonFifoCandidateCount
     << "\n";
  os << "    reduction_candidate_count: "
     << features.reductionCandidateCount << "\n";
  os << "    read_modify_write_count: " << features.readModifyWriteCount
     << "\n";
  os << "    loop_carried_accumulator_count: "
     << features.loopCarriedAccumulatorCount << "\n";
  os << "    partial_sum_stream_candidate_count: "
     << features.partialSumStreamCandidateCount << "\n";
  os << "    fanout_edge_count: " << features.fanoutEdgeCount << "\n";
  os << "    waw_hazard_candidate_count: "
     << features.wawHazardCandidateCount << "\n";
  os << "    isl_distance_edge_count: " << features.islDistanceEdgeCount
     << "\n";
  os << "    text_fallback_distance_edge_count: "
     << features.textFallbackDistanceEdgeCount << "\n";
  os << "    complete_constant_distance_edge_count: "
     << features.completeConstantDistanceEdgeCount << "\n";
  os << "    unknown_distance_edge_count: "
     << features.unknownDistanceEdgeCount << "\n";
  const auto &parts = features.partitionOpportunities;
  os << "    partition_opportunity_counts:\n";
  os << "      split_producer_consumer: " << parts.splitProducerConsumer
     << "\n";
  os << "      keep_fused: " << parts.keepFused << "\n";
  os << "      isolate_reduction: " << parts.isolateReduction << "\n";
  os << "      broadcast_fanout: " << parts.broadcastFanout << "\n";
  os << "      memory_backed_edge: " << parts.memoryBackedEdge << "\n";
  os << "      avoid_partition: " << parts.avoidPartition << "\n";
  os << "      unknown: " << parts.unknown << "\n";
  os << "    unsupported_reason_histogram:";
  if (features.unsupportedReasonHistogram.empty())
    os << " <none>";
  else {
    for (const auto &entry : features.unsupportedReasonHistogram)
      os << " " << entry.first() << ": " << entry.second;
  }
  os << "\n";
}

static void printPartitionOpportunitiesJson(
    llvm::ArrayRef<PolyhedralPartitionOpportunity> opportunities,
    bool enabled, llvm::raw_ostream &os) {
  os << "  \"partition_opportunities\": {\n";
  os << "    \"enabled\": " << (enabled ? "true" : "false");
  if (!enabled) {
    os << "\n  },\n";
    return;
  }
  os << ",\n    \"opportunities\": [\n";
  for (auto pair : llvm::enumerate(opportunities)) {
    const PolyhedralPartitionOpportunity &opp = pair.value();
    os << "      {\"id\": " << opp.opportunityId << ", \"recommendation\": ";
    printJsonString(stringifyPartitionRecommendation(opp.recommendation), os);
    os << ", \"confidence\": ";
    printJsonString(stringifyPartitionConfidence(opp.confidence), os);
    os << ", \"nodes\": [";
    printUnsignedListJson(opp.nodeIds, os);
    os << "], \"edges\": [";
    printUnsignedListJson(opp.edgeIds, os);
    os << "], \"memrefs\": [";
    printUnsignedListJson(opp.memrefIds, os);
    os << "], \"reductions\": [";
    printUnsignedListJson(opp.reductionIds, os);
    os << "], \"reason\": ";
    printJsonString(opp.reason, os);
    os << ", \"evidence\": ";
    printJsonString(opp.evidenceSummary, os);
    os << ", \"blocked_by_waw_hazard\": "
       << (opp.blockedByWawHazard ? "true" : "false")
       << ", \"blocked_by_unsupported\": "
       << (opp.blockedByUnsupported ? "true" : "false")
       << ", \"depends_on_experimental_war\": "
       << (opp.dependsOnExperimentalWar ? "true" : "false")
       << ", \"coverage_complete\": "
       << (opp.coverageComplete ? "true" : "false") << "}";
    if (pair.index() + 1 != opportunities.size())
      os << ",";
    os << "\n";
  }
  os << "    ]\n  },\n";
}

static void printDseFeaturesJson(const PolyhedralDseFeatures &features,
                                 bool enabled, llvm::raw_ostream &os) {
  os << "  \"polyhedral_dse_features\": {\n";
  os << "    \"enabled\": " << (enabled ? "true" : "false");
  if (!enabled) {
    os << "\n  },\n";
    return;
  }
  const auto &parts = features.partitionOpportunities;
  os << ",\n    \"kernel\": ";
  printJsonString(features.kernel, os);
  os << ",\n    \"source_kind\": ";
  printJsonString(features.sourceKind, os);
  os << ",\n    \"validation_mode\": ";
  printJsonString(features.validationMode, os);
  os << ",\n    \"coverage_complete\": "
     << (features.coverageComplete ? "true" : "false")
     << ",\n    \"stmt_count\": " << features.stmtCount
     << ",\n    \"original_access_count\": " << features.originalAccessCount
     << ",\n    \"access_instance_count\": " << features.accessInstanceCount
     << ",\n    \"node_count\": " << features.nodeCount
     << ",\n    \"edge_count\": " << features.edgeCount
     << ",\n    \"exact_attributed_edge_count\": "
     << features.exactAttributedEdgeCount
     << ",\n    \"ambiguous_attributed_edge_count\": "
     << features.ambiguousAttributedEdgeCount
     << ",\n    \"unattributed_edge_count\": "
     << features.unattributedEdgeCount
     << ",\n    \"fifo_candidate_count\": " << features.fifoCandidateCount
     << ",\n    \"maybe_fifo_candidate_count\": "
     << features.maybeFifoCandidateCount
     << ",\n    \"non_fifo_candidate_count\": "
     << features.nonFifoCandidateCount
     << ",\n    \"reduction_candidate_count\": "
     << features.reductionCandidateCount
     << ",\n    \"read_modify_write_count\": "
     << features.readModifyWriteCount
     << ",\n    \"loop_carried_accumulator_count\": "
     << features.loopCarriedAccumulatorCount
     << ",\n    \"partial_sum_stream_candidate_count\": "
     << features.partialSumStreamCandidateCount
     << ",\n    \"fanout_edge_count\": " << features.fanoutEdgeCount
     << ",\n    \"waw_hazard_candidate_count\": "
     << features.wawHazardCandidateCount
     << ",\n    \"isl_distance_edge_count\": "
     << features.islDistanceEdgeCount
     << ",\n    \"text_fallback_distance_edge_count\": "
     << features.textFallbackDistanceEdgeCount
     << ",\n    \"complete_constant_distance_edge_count\": "
     << features.completeConstantDistanceEdgeCount
     << ",\n    \"unknown_distance_edge_count\": "
     << features.unknownDistanceEdgeCount
     << ",\n    \"footprint_count\": " << features.footprintCount
     << ",\n    \"write_footprint_disjoint_pair_count\": "
     << features.writeFootprintDisjointPairCount
     << ",\n    \"write_footprint_overlap_pair_count\": "
     << features.writeFootprintOverlapPairCount
     << ",\n    \"waw_hazard_suppressed_by_disjoint_footprint_count\": "
     << features.wawHazardSuppressedByDisjointFootprintCount
     << ",\n    \"equal_read_footprint_broadcast_count\": "
     << features.equalReadFootprintBroadcastCount
     << ",\n    \"disjoint_read_footprint_partition_candidate_count\": "
     << features.disjointReadFootprintPartitionCandidateCount
     << ",\n    \"array_banking_candidate_count\": "
     << features.arrayBankingCandidateCount
     << ",\n    \"array_banking_bankable_count\": "
     << features.arrayBankingBankableCount
     << ",\n    \"array_banking_maybe_count\": "
     << features.arrayBankingMaybeCount
     << ",\n    \"array_banking_blocked_count\": "
     << features.arrayBankingBlockedCount
     << ",\n    \"array_banking_unknown_count\": "
     << features.arrayBankingUnknownCount
     << ",\n    \"array_banking_dim_inferred_count\": "
     << features.arrayBankingDimInferredCount
     << ",\n    \"array_banking_waw_blocker_count\": "
     << features.arrayBankingWawBlockerCount
     << ",\n    \"array_banking_guard_blocker_count\": "
     << features.arrayBankingGuardBlockerCount
     << ",\n    \"array_banking_reduction_interaction_count\": "
     << features.arrayBankingReductionInteractionCount
     << ",\n    \"partition_opportunity_counts\": {"
     << "\"split_producer_consumer\": " << parts.splitProducerConsumer
     << ", \"keep_fused\": " << parts.keepFused
     << ", \"isolate_reduction\": " << parts.isolateReduction
     << ", \"broadcast_fanout\": " << parts.broadcastFanout
     << ", \"memory_backed_edge\": " << parts.memoryBackedEdge
     << ", \"avoid_partition\": " << parts.avoidPartition
     << ", \"unknown\": " << parts.unknown << "}"
     << ",\n    \"unsupported_reason_histogram\": {";
  for (auto it = features.unsupportedReasonHistogram.begin();
       it != features.unsupportedReasonHistogram.end(); ++it) {
    if (it != features.unsupportedReasonHistogram.begin())
      os << ", ";
    printJsonString(it->first(), os);
    os << ": " << it->second;
  }
  os << "}\n  },\n";
}

static void printHlsPrepHuman(const PolyhedralHlsPrepPlan &plan, bool enabled,
                              llvm::raw_ostream &os) {
  os << "  hls_preparation:\n";
  os << "    enabled: " << (enabled ? "true" : "false") << "\n";
  if (!enabled)
    return;
  os << "    overall_readiness: " << plan.overallReadiness << "\n";
  os << "    recommended_outputs:";
  if (plan.recommendedOutputs.empty())
    os << " <none>";
  else {
    for (const std::string &output : plan.recommendedOutputs)
      os << " " << output;
  }
  os << "\n";
  os << "    strategy: " << plan.strategySummary << "\n";
  os << "    comparison_readiness:\n";
  os << "      streamhls_dfg_comparison: doc_only\n";
  os << "      streamhls_reason: default DFG/FIFO construction is "
        "transformation-coupled\n";
  os << "      codo_comparison: doc_only\n";
  os << "      codo_reason: external repository reviewed read-only\n";
  os << "    hints:\n";
  for (const PolyhedralHlsPrepHint &hint : plan.hints) {
    os << "      - id: " << hint.hintId << "\n";
    os << "        kind: " << hint.kind << "\n";
    os << "        recommendation: " << hint.recommendation << "\n";
    os << "        readiness: " << hint.readiness << "\n";
    os << "        confidence: " << hint.confidence << "\n";
    os << "        nodes:";
    printUnsignedList(hint.nodeIds, os);
    os << "\n        edges:";
    printUnsignedList(hint.edgeIds, os);
    os << "\n        memrefs:";
    printUnsignedList(hint.memrefIds, os);
    os << "\n        reductions:";
    printUnsignedList(hint.reductionIds, os);
    os << "\n        reason: " << hint.reason << "\n";
  }
}

static void printHlsPrepJson(const PolyhedralHlsPrepPlan &plan, bool enabled,
                             llvm::raw_ostream &os) {
  os << "  \"hls_preparation\": {\n";
  os << "    \"enabled\": " << (enabled ? "true" : "false");
  if (!enabled) {
    os << "\n  },\n";
    return;
  }
  os << ",\n    \"overall_readiness\": ";
  printJsonString(plan.overallReadiness, os);
  os << ",\n    \"recommended_outputs\": [";
  for (auto pair : llvm::enumerate(plan.recommendedOutputs)) {
    if (pair.index() != 0)
      os << ", ";
    printJsonString(pair.value(), os);
  }
  os << "],\n    \"strategy\": ";
  printJsonString(plan.strategySummary, os);
  os << ",\n    \"comparison_readiness\": {";
  os << "\"streamhls_dfg_comparison\": \"doc_only\", ";
  os << "\"streamhls_reason\": ";
  printJsonString("default DFG/FIFO construction is transformation-coupled", os);
  os << ", \"codo_comparison\": \"doc_only\", \"codo_reason\": ";
  printJsonString("external repository reviewed read-only", os);
  os << "},\n    \"hints\": [\n";
  for (auto pair : llvm::enumerate(plan.hints)) {
    const PolyhedralHlsPrepHint &hint = pair.value();
    os << "      {\"id\": " << hint.hintId << ", \"kind\": ";
    printJsonString(hint.kind, os);
    os << ", \"recommendation\": ";
    printJsonString(hint.recommendation, os);
    os << ", \"readiness\": ";
    printJsonString(hint.readiness, os);
    os << ", \"confidence\": ";
    printJsonString(hint.confidence, os);
    os << ", \"nodes\": [";
    printUnsignedListJson(hint.nodeIds, os);
    os << "], \"edges\": [";
    printUnsignedListJson(hint.edgeIds, os);
    os << "], \"memrefs\": [";
    printUnsignedListJson(hint.memrefIds, os);
    os << "], \"reductions\": [";
    printUnsignedListJson(hint.reductionIds, os);
    os << "], \"reason\": ";
    printJsonString(hint.reason, os);
    os << "}";
    if (pair.index() + 1 != plan.hints.size())
      os << ",";
    os << "\n";
  }
  os << "    ]\n  },\n";
}

static unsigned sumHistogram(const llvm::StringMap<unsigned> &histogram) {
  unsigned total = 0;
  for (const auto &entry : histogram)
    total += entry.second;
  return total;
}

static void mergeHistogram(llvm::StringMap<unsigned> &dst,
                           const llvm::StringMap<unsigned> &src) {
  for (const auto &entry : src)
    dst[entry.first()] += entry.second;
}

static void printHistogramJson(const llvm::StringMap<unsigned> &histogram,
                               llvm::raw_ostream &os) {
  os << "{";
  bool first = true;
  for (const auto &entry : histogram) {
    if (!first)
      os << ", ";
    first = false;
    printJsonString(entry.first(), os);
    os << ": " << entry.second;
  }
  os << "}";
}

static void printSidepathSummaryBlocks(const PolyhedralScop &scop,
                                       bool computeDeps, bool dumpDataflowGraph,
                                       bool dumpPartitionOpportunities,
                                       bool dumpHlsPrepPlan,
                                       llvm::raw_ostream &os) {
  const PolyhedralDataflowFeatures emptyPdfgFeatures;
  const PolyhedralDataflowFeatures &pdfg =
      dumpDataflowGraph ? scop.dataflowGraph.features : emptyPdfgFeatures;
  const PolyhedralDseFeatures &dse = scop.dseFeatures;
  const PolyhedralHlsPrepPlan &hlsPrep = scop.hlsPrepPlan;

  llvm::StringMap<unsigned> unsupportedHistogram;
  for (const auto &entry : scop.coverage.unsupportedReasonHistogram)
    unsupportedHistogram[entry.first] += entry.second;
  if (dumpDataflowGraph)
    mergeHistogram(unsupportedHistogram, pdfg.unsupportedReasonHistogram);
  if (dumpPartitionOpportunities)
    mergeHistogram(unsupportedHistogram, dse.unsupportedReasonHistogram);

  const bool coverageComplete = scop.coverage.skippedInstances == 0 &&
                                scop.islUnionSkipped == 0 &&
                                (!dumpDataflowGraph || pdfg.coverageComplete);

  os << "  \"schema_version\": "
     << polyhedral::kPolyhedralSidepathJsonSchemaVersion << ",\n";
  os << "  \"tool\": \"streamhls-polyhedral-sidepath\",\n";
  os << "  \"kernel\": ";
  printJsonString(scop.functionName, os);
  os << ",\n  \"source_kind\": ";
  printJsonString(scop.sourceKind, os);
  os << ",\n  \"validation_mode\": ";
  printJsonString(scop.validationMode, os);
  os << ",\n";

  os << "  \"polyhedral_scop_summary\": {\n";
  os << "    \"status\": \"available\",\n";
  os << "    \"function\": ";
  printJsonString(scop.functionName, os);
  os << ",\n    \"grouping_mode\": ";
  printJsonString(scop.groupingMode, os);
  os << ",\n    \"statement_count\": " << scop.statements.size()
     << ",\n    \"access_instance_count\": " << scop.accessInstances.size()
     << ",\n    \"original_access_count\": " << scop.originalAccesses.size()
     << ",\n    \"memref_count\": " << scop.memrefs.size()
     << ",\n    \"affine_for_count\": " << scop.affineForCount
     << ",\n    \"affine_load_count\": " << scop.affineLoadCount
     << ",\n    \"affine_store_count\": " << scop.affineStoreCount
     << ",\n    \"write_rooted_stmt_count\": " << scop.writeRootedStmtCount
     << ",\n    \"coverage_complete\": "
     << (coverageComplete ? "true" : "false")
     << ",\n    \"skipped_instances\": " << scop.coverage.skippedInstances
     << ",\n    \"isl_union_skipped\": " << scop.islUnionSkipped << "\n";
  os << "  },\n";

  os << "  \"dependence_summary\": {\n";
  os << "    \"status\": ";
  if (!computeDeps)
    printJsonString("unavailable", os);
  else if (scop.dependences.coverage.skippedInstances > 0)
    printJsonString("partial", os);
  else
    printJsonString("available", os);
  os << ",\n    \"enabled\": " << (computeDeps ? "true" : "false")
     << ",\n    \"raw_status\": ";
  printJsonString(computeDeps ? scop.dependences.raw.status : "unknown", os);
  os << ",\n    \"raw_completeness\": ";
  printJsonString(computeDeps ? stringifyDependenceCompleteness(
                                    scop.dependences.raw.completeness)
                              : "unknown",
                  os);
  os << ",\n    \"war_completeness\": ";
  printJsonString(computeDeps ? stringifyDependenceCompleteness(
                                    scop.dependences.war.completeness)
                              : "unknown",
                  os);
  os << ",\n    \"waw_completeness\": ";
  printJsonString(computeDeps ? stringifyDependenceCompleteness(
                                    scop.dependences.waw.completeness)
                              : "unknown",
                  os);
  os << ",\n    \"skipped_instances\": "
     << (computeDeps ? scop.dependences.coverage.skippedInstances : 0)
     << "\n  },\n";

  const PolyhedralIslEvidenceSummary &islEv = scop.islEvidenceSummary;
  os << "  \"isl_evidence_summary\": {\n";
  os << "    \"live_isl_dependence_map_count\": "
     << (computeDeps ? islEv.liveIslDependenceMapCount : 0)
     << ",\n    \"live_isl_footprint_set_count\": "
     << (computeDeps ? islEv.liveIslFootprintSetCount : 0)
     << ",\n    \"live_isl_schedule_map_available\": "
     << (islEv.liveIslScheduleMapAvailable ? "true" : "false")
     << ",\n    \"live_isl_waw_relation_count\": "
     << (computeDeps ? islEv.liveIslWawRelationCount : 0)
     << ",\n    \"live_isl_flow_waw_map_count\": "
     << (computeDeps ? islEv.liveIslFlowWawMapCount : 0)
     << ",\n    \"text_reparse_fallback_count\": "
     << islEv.textReparseFallbackCount
     << ",\n    \"text_reparse_fallback_distance_count\": "
     << islEv.textReparseFallbackDistanceCount
     << ",\n    \"text_reparse_fallback_waw_count\": "
     << islEv.textReparseFallbackWawCount
     << ",\n    \"text_reparse_fallback_footprint_count\": "
     << islEv.textReparseFallbackFootprintCount
     << ",\n    \"fallback_reasons\": [";
  for (auto it = islEv.fallbackReasons.begin();
       it != islEv.fallbackReasons.end(); ++it) {
    if (it != islEv.fallbackReasons.begin())
      os << ", ";
    printJsonString(*it, os);
  }
  os << "]\n  },\n";
  printScheduleTrustJson(scop, computeDeps, os);
  printProducerConsumerProofsJson(scop, computeDeps, os);
  printMemoryPlansJson(scop, computeDeps, os);
  printEvidenceReadinessJson(scop, computeDeps || dumpDataflowGraph, os);

  os << "  \"pdfg_summary\": {\n";
  os << "    \"status\": ";
  printJsonString(dumpDataflowGraph ? "available" : "unavailable", os);
  os << ",\n    \"enabled\": " << (dumpDataflowGraph ? "true" : "false")
     << ",\n    \"node_count\": " << pdfg.nodeCount
     << ",\n    \"edge_count\": " << pdfg.edgeCount
     << ",\n    \"raw_edge_count\": " << pdfg.rawEdgeCount
     << ",\n    \"war_edge_count\": " << pdfg.warEdgeCount
     << ",\n    \"waw_edge_count\": " << pdfg.wawEdgeCount
     << ",\n    \"memory_reuse_edge_count\": " << pdfg.memoryReuseEdgeCount
     << ",\n    \"exact_attributed_edge_count\": "
     << pdfg.exactAttributedEdgeCount
     << ",\n    \"ambiguous_attributed_edge_count\": "
     << pdfg.ambiguousAttributedEdgeCount
     << ",\n    \"unattributed_edge_count\": " << pdfg.unattributedEdgeCount
     << ",\n    \"fanout_edge_count\": " << pdfg.fanoutEdgeCount
     << ",\n    \"footprint_count\": " << pdfg.footprintCount
     << ",\n    \"write_footprint_disjoint_pair_count\": "
     << pdfg.writeFootprintDisjointPairCount
     << ",\n    \"waw_hazard_suppressed_by_disjoint_footprint_count\": "
     << pdfg.wawHazardSuppressedByDisjointFootprintCount
     << ",\n    \"equal_read_footprint_broadcast_count\": "
     << pdfg.equalReadFootprintBroadcastCount
     << ",\n    \"coverage_complete\": "
     << (pdfg.coverageComplete ? "true" : "false") << "\n  },\n";

  os << "  \"fifo_summary\": {\n";
  os << "    \"status\": ";
  printJsonString(dumpDataflowGraph ? "available" : "unavailable", os);
  os << ",\n    \"enabled\": " << (dumpDataflowGraph ? "true" : "false")
     << ",\n    \"fifo_yes\": " << pdfg.fifoCandidateCount
     << ",\n    \"fifo_maybe\": " << pdfg.maybeFifoCandidateCount
     << ",\n    \"fifo_no\": " << pdfg.nonFifoCandidateCount
     << ",\n    \"estimated_fifo_edge_count\": "
     << pdfg.estimatedFifoEdgeCount << "\n  },\n";

  os << "  \"reduction_summary\": {\n";
  os << "    \"status\": ";
  printJsonString(dumpDataflowGraph ? "available" : "unavailable", os);
  os << ",\n    \"enabled\": " << (dumpDataflowGraph ? "true" : "false")
     << ",\n    \"reduction_candidate_count\": "
     << pdfg.reductionCandidateCount
     << ",\n    \"read_modify_write_count\": " << pdfg.readModifyWriteCount
     << ",\n    \"loop_carried_accumulator_count\": "
     << pdfg.loopCarriedAccumulatorCount
     << ",\n    \"partial_sum_stream_candidate_count\": "
     << pdfg.partialSumStreamCandidateCount
     << ",\n    \"init_update_final_candidate_count\": "
     << pdfg.initUpdateFinalCandidateCount
     << ",\n    \"private_scalar_candidate_count\": "
     << pdfg.privateScalarCandidateCount
     << ",\n    \"unknown_reduction_count\": " << pdfg.unknownReductionCount
     << ",\n    \"reduction_isolatable_count\": "
     << pdfg.reductionIsolatableCount
     << ",\n    \"reduction_maybe_isolatable_count\": "
     << pdfg.reductionMaybeIsolatableCount
     << ",\n    \"reduction_blocked_count\": " << pdfg.reductionBlockedCount
     << ",\n    \"reduction_unknown_legality_count\": "
     << pdfg.reductionUnknownLegalityCount
     << ",\n    \"reduction_waw_blocker_count\": "
     << pdfg.reductionWawBlockerCount
     << ",\n    \"reduction_symbolic_distance_count\": "
     << pdfg.reductionSymbolicDistanceCount
     << ",\n    \"reduction_guarded_update_count\": "
     << pdfg.reductionGuardedUpdateCount
     << ",\n    \"reduction_record_count\": " << scop.reductions.size()
     << "\n  },\n";

  const PolyhedralArrayBankingSummary &banking = scop.arrayBankingSummary;
  os << "  \"array_banking_summary\": {\n";
  os << "    \"status\": ";
  printJsonString(dumpDataflowGraph ? "available" : "unavailable", os);
  os << ",\n    \"enabled\": " << (dumpDataflowGraph ? "true" : "false")
     << ",\n    \"array_banking_candidate_count\": "
     << banking.arrayBankingCandidateCount
     << ",\n    \"array_banking_bankable_count\": "
     << banking.arrayBankingBankableCount
     << ",\n    \"array_banking_maybe_count\": "
     << banking.arrayBankingMaybeCount
     << ",\n    \"array_banking_blocked_count\": "
     << banking.arrayBankingBlockedCount
     << ",\n    \"array_banking_unknown_count\": "
     << banking.arrayBankingUnknownCount
     << ",\n    \"array_banking_dim_inferred_count\": "
     << banking.arrayBankingDimInferredCount
     << ",\n    \"array_banking_waw_blocker_count\": "
     << banking.arrayBankingWawBlockerCount
     << ",\n    \"array_banking_guard_blocker_count\": "
     << banking.arrayBankingGuardBlockerCount
     << ",\n    \"array_banking_reduction_interaction_count\": "
     << banking.arrayBankingReductionInteractionCount
     << ",\n    \"banking_record_count\": "
     << scop.arrayBankingDiagnostics.size() << "\n  },\n";

  static const PolyhedralPartitionOpportunityCounts kEmptyPartitionCounts;
  const auto &parts = dumpPartitionOpportunities ? dse.partitionOpportunities
                                                 : kEmptyPartitionCounts;
  os << "  \"partition_summary\": {\n";
  os << "    \"status\": ";
  printJsonString(dumpPartitionOpportunities ? "available" : "unavailable", os);
  os << ",\n    \"enabled\": "
     << (dumpPartitionOpportunities ? "true" : "false")
     << ",\n    \"split_producer_consumer\": " << parts.splitProducerConsumer
     << ",\n    \"keep_fused\": " << parts.keepFused
     << ",\n    \"isolate_reduction\": " << parts.isolateReduction
     << ",\n    \"broadcast_fanout\": " << parts.broadcastFanout
     << ",\n    \"memory_backed_edge\": " << parts.memoryBackedEdge
     << ",\n    \"avoid_partition\": " << parts.avoidPartition
     << ",\n    \"unknown\": " << parts.unknown
     << ",\n    \"opportunity_count\": " << scop.partitionOpportunities.size()
     << "\n  },\n";

  os << "  \"hls_prep_summary\": {\n";
  os << "    \"status\": ";
  printJsonString(dumpHlsPrepPlan ? "available" : "unavailable", os);
  os << ",\n    \"enabled\": " << (dumpHlsPrepPlan ? "true" : "false")
     << ",\n    \"overall_readiness\": ";
  printJsonString(dumpHlsPrepPlan ? hlsPrep.overallReadiness : "not_ready", os);
  os << ",\n    \"hint_count\": "
     << (dumpHlsPrepPlan ? hlsPrep.hints.size() : 0) << "\n  },\n";

  os << "  \"unsupported_summary\": {\n";
  os << "    \"status\": \"available\",\n";
  os << "    \"unsupported_count\": " << sumHistogram(unsupportedHistogram)
     << ",\n    \"unsupported_reason_histogram\": ";
  printHistogramJson(unsupportedHistogram, os);
  os << "\n  },\n";

  os << "  \"diagnostic_status\": {\n";
  os << "    \"overall\": ";
  if (!coverageComplete)
    printJsonString("partial", os);
  else if (!computeDeps || !dumpDataflowGraph || !dumpPartitionOpportunities)
    printJsonString("partial", os);
  else
    printJsonString("available", os);
  os << ",\n    \"compute_deps\": ";
  printJsonString(computeDeps ? "available" : "unavailable", os);
  os << ",\n    \"pdfg\": ";
  printJsonString(dumpDataflowGraph ? "available" : "unavailable", os);
  os << ",\n    \"partition_opportunities\": ";
  printJsonString(dumpPartitionOpportunities ? "available" : "unavailable", os);
  os << ",\n    \"hls_prep_plan\": ";
  printJsonString(dumpHlsPrepPlan ? "available" : "unavailable", os);
  os << "\n  },\n";
}

} // namespace

void polyhedral::dumpPolyhedralScopHuman(const PolyhedralScop &scop,
                                         bool withDfg, bool computeDeps,
                                         bool dumpDataflowGraph,
                                         bool dumpPartitionOpportunities,
                                         bool dumpHlsPrepPlan,
                                         llvm::raw_ostream &os) {
  os << "streamhls-dump-polyhedral-info\n";
  os << "  function: " << scop.functionName << "\n";
  os << "  stage: " << scop.stageName << "\n";
  os << "  grouping_mode: " << scop.groupingMode << "\n";
  os << "  affine.for: " << scop.affineForCount << "\n";
  os << "  affine.load: " << scop.affineLoadCount << "\n";
  os << "  affine.store: " << scop.affineStoreCount << "\n";
  os << "  statement_count: " << scop.statements.size() << "\n";
  os << "  access_instance_count: " << scop.accessInstances.size() << "\n";
  os << "  original_access_count: " << scop.originalAccesses.size() << "\n";
  os << "  memref_count: " << scop.memrefs.size() << "\n";
  os << "  write_rooted_stmts: " << scop.writeRootedStmtCount << "\n";
  os << "  affine_block_stmts: " << scop.affineBlockStmtCount << "\n";
  os << "  access_centric_stmts: " << scop.accessCentricStmtCount << "\n";
  os << "  with-dfg: " << (withDfg ? "requested" : "false") << "\n";
  os << "  compute-deps: " << (computeDeps ? "requested" : "false") << "\n";
  os << "  dump-dataflow-graph: "
     << (dumpDataflowGraph ? "requested" : "false") << "\n";
  os << "  dump-partition-opportunities: "
     << (dumpPartitionOpportunities ? "requested" : "false") << "\n";
  os << "  dump-hls-prep-plan: "
     << (dumpHlsPrepPlan ? "requested" : "false") << "\n";
  os << "  flow-smoke: " << scop.flowSmokeStatus << "\n";
  os << "  isl-smoke: " << getISLSmokeString() << "\n";

  os << "  input_pipeline:\n";
  os << "    source_kind: " << scop.sourceKind << "\n";
  os << "    prep_pipeline: "
     << (scop.prepPipeline.empty() ? "<none>" : scop.prepPipeline) << "\n";
  os << "    prep_pass_count: " << scop.prepPassCount << "\n";
  os << "    validation_mode: " << scop.validationMode << "\n";

  os << "  isl_conversion:\n";
  os << "    symbols_supported: " << (scop.symbolsSupported ? "true" : "false")
     << "\n";
  os << "    locals_supported: " << (scop.localsSupported ? "true" : "false")
     << "\n";
  os << "    relation_inequalities_supported: "
     << (scop.relationInequalitiesSupported ? "true" : "false") << "\n";
  os << "    guarded_access_supported: "
     << (scop.guardedAccessSupported ? "true" : "false") << "\n";
  os << "    guard_to_domain_converted_count: "
     << scop.guardToDomainConvertedCount << "\n";
  os << "    guard_to_domain_failed_count: "
     << scop.guardToDomainFailedCount << "\n";
  os << "    union_kind: " << scop.unionKind << "\n";
  os << "    ctx_mode: " << scop.ctxMode << "\n";
  if (!scop.scopSymbolNames.empty()) {
    os << "    symbol_names:";
    for (const std::string &symbol : scop.scopSymbolNames)
      os << " " << symbol;
    os << "\n";
  }

  os << "  scop_unions:\n";
  os << "    domain: " << scop.unionDomainText << "\n";
  os << "    read: " << scop.readUnionMapText << "\n";
  os << "    write: " << scop.writeUnionMapText << "\n";
  os << "    schedule: " << scop.scheduleUnionMapText << "\n";
  os << "    isl_domain: " << scop.islUnionDomainText << "\n";
  os << "    isl_read: " << scop.islReadUnionMapText << "\n";
  os << "    isl_write: " << scop.islWriteUnionMapText << "\n";
  os << "    isl_schedule: " << scop.islScheduleUnionMapText << "\n";
  os << "    original_schedule_status: " << scop.originalScheduleStatus << "\n";
  os << "    schedule_source: " << scop.scheduleSource << "\n";
  os << "    schedule_semantics_class: " << scop.scheduleSemanticsClass << "\n";
  os << "    schedule_dimension_order: " << scop.scheduleDimensionOrder << "\n";
  os << "    schedule_false_order_guard: "
     << (scop.scheduleFalseOrderGuard ? "true" : "false") << "\n";
  os << "    derived_schedule_map: " << scop.derivedScheduleMapText << "\n";
  os << "    entries: domain=" << scop.islUnionDomainEntries
     << " read=" << scop.islUnionReadEntries
     << " write=" << scop.islUnionWriteEntries
     << " schedule=" << scop.islUnionScheduleEntries << "\n";
  os << "    skipped: " << scop.islUnionSkipped << "\n";
  os << "    skipped_reasons:";
  if (scop.islUnionSkippedReasons.empty())
    os << " <none>";
  else {
    for (const std::string &reason : scop.islUnionSkippedReasons)
      os << " " << reason;
  }
  os << "\n";

  if (!scop.sharedLoadDiagnostics.empty()) {
    os << "  shared_load_diagnostics:\n";
    for (const std::string &diag : scop.sharedLoadDiagnostics)
      os << "    " << diag << "\n";
  }

  printCoverageHuman(scop.coverage, os);
  printDependencesHuman(scop.dependences, computeDeps, os);
  if (computeDeps)
    printDependenceFactsHuman(scop.dependenceFacts, os);
  printAccessFootprintsHuman(scop, os);
  printDataflowGraphHuman(scop.dataflowGraph, dumpDataflowGraph, os);
  printReductionsHuman(scop.reductions, dumpDataflowGraph, os);
  printArrayBankingHuman(scop.arrayBankingDiagnostics, dumpDataflowGraph, os);
  printPartitionOpportunitiesHuman(scop.partitionOpportunities,
                                   dumpPartitionOpportunities, os);
  printDseFeaturesHuman(scop.dseFeatures, dumpPartitionOpportunities, os);
  printHlsPrepHuman(scop.hlsPrepPlan, dumpHlsPrepPlan, os);

  if (!scop.memrefs.empty()) {
    os << "  memref-table:\n";
    for (auto pair : llvm::enumerate(scop.memrefs)) {
      os << "    memref#" << pair.index() << " (M" << pair.index() << "): ";
      printMemRef(pair.value(), os);
      os << "\n";
    }
  }

  if (!scop.statements.empty()) {
    os << "  statements:\n";
    for (const auto &stmt : scop.statements) {
      os << "    stmt#" << stmt.stmtId << " " << stmt.name
         << " kind=" << stringifyStatementKind(stmt.kind) << "\n";
      os << "      tuple: " << stmt.domainTupleName << "\n";
      os << "      anchor: ";
      printOp(stmt.anchor, os);
      os << "\n";
      os << "      root: ";
      printOp(stmt.rootOp, os);
      os << "\n";
      os << "      lexical_order: " << stmt.lexicalOrder << "\n";
      os << "      domain: " << stmt.domainText << "\n";
      os << "      isl_domain: " << stmt.islDomainText << "\n";
      os << "      schedule: " << stmt.scheduleText << "\n";
      os << "      isl_schedule: " << stmt.islScheduleText << "\n";
      os << "      internal_ops: ";
      printInternalOps(stmt, os);
      os << "\n";
      os << "      access_instances:";
      for (AccessId instanceId : stmt.accessInstanceIds)
        os << " A" << instanceId;
      os << "\n";
    }
  }

  if (!scop.originalAccesses.empty()) {
    os << "  original_accesses:\n";
    for (const auto &original : scop.originalAccesses) {
      os << "    originalOp#" << original.originalOpId << " kind="
         << stringifyAccessKind(original.kind) << " op=" << original.opName
         << "\n";
      os << "      loc: " << original.locText << "\n";
      os << "      memref#" << original.memrefId << "\n";
      os << "      affine-map: " << original.affineMapText << "\n";
    }
  }

  if (!scop.accessInstances.empty()) {
    os << "  access_instances:\n";
    for (const auto &instance : scop.accessInstances) {
      os << "    instance#" << instance.accessInstanceId << " originalOp#"
         << instance.originalOpId << " stmt#" << instance.stmtId
         << " memref#" << instance.memrefId << " (" << instance.accessTupleName
         << ")"
         << " kind=" << stringifyAccessKind(instance.kind)
         << " guard=" << stringifyGuardKind(instance.guardKind);
      if (instance.guardKind != GuardKind::None) {
        os << " guard_to_domain="
           << stringifyGuardToDomainStatus(instance.guardToDomainStatus);
        if (!instance.guardToDomainReason.empty())
          os << " (" << instance.guardToDomainReason << ")";
      }
      if (instance.isClonedInstance)
        os << " cloned";
      os << "\n";
      os << "      op: ";
      printOp(instance.op, os);
      os << "\n";
      os << "      affine-map: " << instance.affineMapText << "\n";
      os << "      domain: " << instance.domainText << "\n";
      os << "      effective-domain: " << instance.effectiveDomainText << "\n";
      os << "      relation: " << instance.relationText << "\n";
      os << "      isl_relation: " << instance.islRelationText << "\n";
      if (instance.clonedFromAccessInstanceId)
        os << "      cloned_from_instance: "
           << *instance.clonedFromAccessInstanceId << "\n";
    }
  }
}

void polyhedral::dumpPolyhedralScopJson(const PolyhedralScop &scop,
                                        bool withDfg, bool computeDeps,
                                        bool dumpDataflowGraph,
                                        bool dumpPartitionOpportunities,
                                        bool dumpHlsPrepPlan,
                                        llvm::raw_ostream &os) {
  os << "{\n";
  printSidepathSummaryBlocks(scop, computeDeps, dumpDataflowGraph,
                             dumpPartitionOpportunities, dumpHlsPrepPlan, os);
  os << "  \"pass\": \"streamhls-dump-polyhedral-info\",\n";
  os << "  \"function\": ";
  printJsonString(scop.functionName, os);
  os << ",\n";
  os << "  \"stage\": ";
  printJsonString(scop.stageName, os);
  os << ",\n";
  os << "  \"grouping_mode\": ";
  printJsonString(scop.groupingMode, os);
  os << ",\n";
  os << "  \"affine_for\": " << scop.affineForCount << ",\n";
  os << "  \"affine_load\": " << scop.affineLoadCount << ",\n";
  os << "  \"affine_store\": " << scop.affineStoreCount << ",\n";
  os << "  \"statement_count\": " << scop.statements.size() << ",\n";
  os << "  \"access_instance_count\": " << scop.accessInstances.size()
     << ",\n";
  os << "  \"original_access_count\": " << scop.originalAccesses.size()
     << ",\n";
  os << "  \"memref_count\": " << scop.memrefs.size() << ",\n";
  os << "  \"write_rooted_stmts\": " << scop.writeRootedStmtCount << ",\n";
  os << "  \"affine_block_stmts\": " << scop.affineBlockStmtCount << ",\n";
  os << "  \"access_centric_stmts\": " << scop.accessCentricStmtCount << ",\n";
  os << "  \"with_dfg_requested\": " << (withDfg ? "true" : "false") << ",\n";
  os << "  \"compute_deps_requested\": " << (computeDeps ? "true" : "false")
     << ",\n";
  os << "  \"dump_dataflow_graph_requested\": "
     << (dumpDataflowGraph ? "true" : "false") << ",\n";
  os << "  \"dump_partition_opportunities_requested\": "
     << (dumpPartitionOpportunities ? "true" : "false") << ",\n";
  os << "  \"dump_hls_prep_plan_requested\": "
     << (dumpHlsPrepPlan ? "true" : "false") << ",\n";
  os << "  \"flow_smoke\": ";
  printJsonString(scop.flowSmokeStatus, os);
  os << ",\n";
  os << "  \"isl_smoke\": ";
  printJsonString(getISLSmokeString(), os);
  os << ",\n";
  os << "  \"input_pipeline\": {\n";
  os << "    \"source_kind\": ";
  printJsonString(scop.sourceKind, os);
  os << ",\n    \"prep_pipeline\": ";
  printJsonString(scop.prepPipeline, os);
  os << ",\n    \"prep_pass_count\": " << scop.prepPassCount
     << ",\n    \"validation_mode\": ";
  printJsonString(scop.validationMode, os);
  os << "\n  },\n";
  os << "  \"isl_conversion\": {\n";
  os << "    \"symbols_supported\": " << (scop.symbolsSupported ? "true" : "false")
     << ",\n    \"locals_supported\": "
     << (scop.localsSupported ? "true" : "false")
     << ",\n    \"relation_inequalities_supported\": "
     << (scop.relationInequalitiesSupported ? "true" : "false")
     << ",\n    \"guarded_access_supported\": "
     << (scop.guardedAccessSupported ? "true" : "false")
     << ",\n    \"guard_to_domain_converted_count\": "
     << scop.guardToDomainConvertedCount
     << ",\n    \"guard_to_domain_failed_count\": "
     << scop.guardToDomainFailedCount
     << ",\n    \"union_kind\": ";
  printJsonString(scop.unionKind, os);
  os << ",\n    \"ctx_mode\": ";
  printJsonString(scop.ctxMode, os);
  os << "\n  },\n";
  os << "  \"scop_unions\": {\n";
  os << "    \"domain\": ";
  printJsonString(scop.unionDomainText, os);
  os << ",\n    \"read\": ";
  printJsonString(scop.readUnionMapText, os);
  os << ",\n    \"write\": ";
  printJsonString(scop.writeUnionMapText, os);
  os << ",\n    \"schedule\": ";
  printJsonString(scop.scheduleUnionMapText, os);
  os << ",\n    \"isl_domain\": ";
  printJsonString(scop.islUnionDomainText, os);
  os << ",\n    \"isl_read\": ";
  printJsonString(scop.islReadUnionMapText, os);
  os << ",\n    \"isl_write\": ";
  printJsonString(scop.islWriteUnionMapText, os);
  os << ",\n    \"isl_schedule\": ";
  printJsonString(scop.islScheduleUnionMapText, os);
  os << ",\n    \"entries\": {\"domain\": " << scop.islUnionDomainEntries
     << ", \"read\": " << scop.islUnionReadEntries << ", \"write\": "
     << scop.islUnionWriteEntries << ", \"schedule\": "
     << scop.islUnionScheduleEntries << "}";
  os << ",\n    \"skipped\": " << scop.islUnionSkipped
     << ",\n    \"skipped_reasons\": [";
  for (auto it = scop.islUnionSkippedReasons.begin();
       it != scop.islUnionSkippedReasons.end(); ++it) {
    if (it != scop.islUnionSkippedReasons.begin())
      os << ", ";
    printJsonString(*it, os);
  }
  os << "]\n  },\n";
  os << "  \"original_schedule\": {\n";
  os << "    \"original_schedule_status\": ";
  printJsonString(scop.originalScheduleStatus, os);
  os << ",\n    \"schedule_source\": ";
  printJsonString(scop.scheduleSource, os);
  os << ",\n    \"original_schedule_reason\": ";
  printJsonString(scop.originalScheduleReason, os);
  os << ",\n    \"original_schedule\": ";
  printJsonString(scop.originalScheduleText, os);
  os << ",\n    \"derived_schedule_map\": ";
  printJsonString(scop.derivedScheduleMapText, os);
  os << ",\n    \"flow_based_waw_enabled\": "
     << (scop.flowBasedWawEnabled ? "true" : "false");
  os << ",\n    \"flow_based_waw_status\": ";
  printJsonString(scop.flowBasedWawStatus, os);
  os << ",\n    \"schedule_semantics_class\": ";
  printJsonString(scop.scheduleSemanticsClass, os);
  os << ",\n    \"schedule_dimension_order\": ";
  printJsonString(scop.scheduleDimensionOrder, os);
  os << ",\n    \"schedule_false_order_guard\": "
     << (scop.scheduleFalseOrderGuard ? "true" : "false");
  os << "\n  },\n";
  os << "  \"shared_load_diagnostics\": [";
  for (auto it = scop.sharedLoadDiagnostics.begin();
       it != scop.sharedLoadDiagnostics.end(); ++it) {
    if (it != scop.sharedLoadDiagnostics.begin())
      os << ", ";
    printJsonString(*it, os);
  }
  os << "],\n";
  printCoverageJson(scop.coverage, os);
  printDependencesJson(scop.dependences, computeDeps, os);
  if (computeDeps)
    printDependenceFactsJson(scop.dependenceFacts, os);
  printAccessFootprintsJson(scop, os);
  printWawDiagnosticsJson(scop, computeDeps, os);
  printFlowWawDiagnosticsJson(scop, computeDeps, os);
  printDataflowGraphJson(scop.dataflowGraph, dumpDataflowGraph, os);
  printReductionsJson(scop.reductions, dumpDataflowGraph, os);
  printArrayBankingJson(scop.arrayBankingDiagnostics, dumpDataflowGraph, os);
  printPartitionOpportunitiesJson(scop.partitionOpportunities,
                                  dumpPartitionOpportunities, os);
  printDseFeaturesJson(scop.dseFeatures, dumpPartitionOpportunities, os);
  printHlsPrepJson(scop.hlsPrepPlan, dumpHlsPrepPlan, os);
  os << "  \"original_accesses\": [\n";
  for (auto pair : llvm::enumerate(scop.originalAccesses)) {
    const auto &original = pair.value();
    os << "    {\"original_op_id\": " << original.originalOpId
       << ", \"kind\": ";
    printJsonString(stringifyAccessKind(original.kind), os);
    os << ", \"op_name\": ";
    printJsonString(original.opName, os);
    os << ", \"loc\": ";
    printJsonString(original.locText, os);
    os << ", \"memref_id\": " << original.memrefId << ", \"affine_map\": ";
    printJsonString(original.affineMapText, os);
    os << "}";
    if (pair.index() + 1 != scop.originalAccesses.size())
      os << ",";
    os << "\n";
  }
  os << "  ],\n";
  os << "  \"statements\": [\n";
  for (auto pair : llvm::enumerate(scop.statements)) {
    const auto &stmt = pair.value();
    os << "    {\"stmt_id\": " << stmt.stmtId << ", \"name\": ";
    printJsonString(stmt.name, os);
    os << ", \"tuple\": ";
    printJsonString(stmt.domainTupleName, os);
    os << ", \"kind\": ";
    printJsonString(stringifyStatementKind(stmt.kind), os);
    os << ", \"lexical_order\": " << stmt.lexicalOrder;
    os << ", \"schedule_site\": {";
    os << "\"schedule_site_class\": ";
    printJsonString(stmt.scheduleSite.scheduleSiteClass, os);
    os << ", \"local_order\": " << stmt.scheduleSite.localOrder;
    os << ", \"loop_iv_names\": [";
    for (auto ivIt = stmt.scheduleSite.loopIvNames.begin();
         ivIt != stmt.scheduleSite.loopIvNames.end(); ++ivIt) {
      if (ivIt != stmt.scheduleSite.loopIvNames.begin())
        os << ", ";
      printJsonString(*ivIt, os);
    }
    os << "], \"loop_depths\": [";
    for (auto dIt = stmt.scheduleSite.loopDepths.begin();
         dIt != stmt.scheduleSite.loopDepths.end(); ++dIt) {
      if (dIt != stmt.scheduleSite.loopDepths.begin())
        os << ", ";
      os << *dIt;
    }
    os << "], \"block_order_path\": [";
    for (auto bIt = stmt.scheduleSite.blockOrderPath.begin();
         bIt != stmt.scheduleSite.blockOrderPath.end(); ++bIt) {
      if (bIt != stmt.scheduleSite.blockOrderPath.begin())
        os << ", ";
      os << *bIt;
    }
    os << "]}";
    os << ", \"domain\": ";
    printJsonString(stmt.domainText, os);
    os << ", \"isl_domain\": ";
    printJsonString(stmt.islDomainText, os);
    os << ", \"schedule\": ";
    printJsonString(stmt.scheduleText, os);
    os << ", \"isl_schedule\": ";
    printJsonString(stmt.islScheduleText, os);
    os << ", \"internal_op_count\": " << stmt.internalOps.size();
    os << ", \"access_instances\": [";
    for (auto instanceIt = stmt.accessInstanceIds.begin();
         instanceIt != stmt.accessInstanceIds.end(); ++instanceIt) {
      if (instanceIt != stmt.accessInstanceIds.begin())
        os << ", ";
      os << *instanceIt;
    }
    os << "]}";
    if (pair.index() + 1 != scop.statements.size())
      os << ",";
    os << "\n";
  }
  os << "  ],\n";
  os << "  \"access_instances\": [\n";
  for (auto pair : llvm::enumerate(scop.accessInstances)) {
    const auto &instance = pair.value();
    os << "    {\"access_instance_id\": " << instance.accessInstanceId
       << ", \"original_op_id\": " << instance.originalOpId
       << ", \"stmt_id\": " << instance.stmtId
       << ", \"memref_id\": " << instance.memrefId << ", \"memref_tuple\": ";
    printJsonString(instance.accessTupleName, os);
    os << ", \"kind\": ";
    printJsonString(stringifyAccessKind(instance.kind), os);
    os << ", \"guard\": ";
    printJsonString(stringifyGuardKind(instance.guardKind), os);
    os << ", \"guard_to_domain_status\": ";
    printJsonString(stringifyGuardToDomainStatus(instance.guardToDomainStatus),
                    os);
    os << ", \"guard_to_domain_reason\": ";
    printJsonString(instance.guardToDomainReason, os);
    os << ", \"is_cloned_instance\": "
       << (instance.isClonedInstance ? "true" : "false");
    if (instance.clonedFromAccessInstanceId)
      os << ", \"cloned_from_access_instance_id\": "
         << *instance.clonedFromAccessInstanceId;
    os << ", \"affine_map\": ";
    printJsonString(instance.affineMapText, os);
    os << ", \"domain\": ";
    printJsonString(instance.domainText, os);
    os << ", \"effective_domain\": ";
    printJsonString(instance.effectiveDomainText, os);
    os << ", \"relation\": ";
    printJsonString(instance.relationText, os);
    os << ", \"isl_relation\": ";
    printJsonString(instance.islRelationText, os);
    os << "}";
    if (pair.index() + 1 != scop.accessInstances.size())
      os << ",";
    os << "\n";
  }
  os << "  ]\n";
  os << "}\n";
}
