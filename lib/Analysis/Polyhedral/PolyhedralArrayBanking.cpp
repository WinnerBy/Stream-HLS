#include "streamhls/Analysis/Polyhedral/PolyhedralArrayBanking.h"

#include "streamhls/Analysis/Polyhedral/PolyhedralAccessFootprint.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralGuardDomain.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralReduction.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/aff.h"
#include "isl/set.h"
#include "isl/val.h"
#endif

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyBankingLegalityStatus(
    PolyhedralBankingLegalityStatus status) {
  switch (status) {
  case PolyhedralBankingLegalityStatus::Bankable:
    return "bankable";
  case PolyhedralBankingLegalityStatus::MaybeBankable:
    return "maybe_bankable";
  case PolyhedralBankingLegalityStatus::Blocked:
    return "blocked";
  case PolyhedralBankingLegalityStatus::Unknown:
    return "unknown";
  }
  return "unknown";
}

const char *mlir::streamhls::polyhedral::stringifyBankingPartitionKind(
    PolyhedralBankingPartitionKind kind) {
  switch (kind) {
  case PolyhedralBankingPartitionKind::Block:
    return "block";
  case PolyhedralBankingPartitionKind::Cyclic:
    return "cyclic";
  case PolyhedralBankingPartitionKind::Complete:
    return "complete";
  case PolyhedralBankingPartitionKind::Unknown:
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

static const PolyhedralAccessFootprint *
findFootprint(llvm::ArrayRef<PolyhedralAccessFootprint> footprints,
              unsigned footprintId) {
  for (const PolyhedralAccessFootprint &fp : footprints)
    if (fp.footprintId == footprintId)
      return &fp;
  return nullptr;
}

static PolyhedralFootprintOverlapKind overlapBetween(
    llvm::ArrayRef<PolyhedralFootprintOverlap> overlaps, unsigned lhsId,
    unsigned rhsId) {
  for (const PolyhedralFootprintOverlap &overlap : overlaps) {
    if ((overlap.lhsFootprintId == lhsId &&
         overlap.rhsFootprintId == rhsId) ||
        (overlap.lhsFootprintId == rhsId &&
         overlap.rhsFootprintId == lhsId))
      return overlap.kind;
  }
  return PolyhedralFootprintOverlapKind::Unknown;
}

static bool overlapIsDisjointFamily(PolyhedralFootprintOverlapKind kind) {
  return kind == PolyhedralFootprintOverlapKind::Disjoint;
}

static bool overlapIsOverlapFamily(PolyhedralFootprintOverlapKind kind) {
  switch (kind) {
  case PolyhedralFootprintOverlapKind::Equal:
  case PolyhedralFootprintOverlapKind::Overlaps:
  case PolyhedralFootprintOverlapKind::Contains:
    return true;
  default:
    return false;
  }
}

static unsigned memrefRank(const PolyhedralScop &scop, unsigned memrefId) {
  if (memrefId >= scop.memrefs.size())
    return 0;
  auto shaped = scop.memrefs[memrefId].getType().dyn_cast<mlir::ShapedType>();
  if (!shaped || !shaped.hasRank())
    return 0;
  return shaped.getRank();
}

static bool memrefHasSymbolicBounds(const PolyhedralScop &scop,
                                    unsigned memrefId) {
  for (const PolyhedralDataflowNode &node : scop.dataflowGraph.nodes) {
    if (!node.hasSymbolicBounds)
      continue;
    if (llvm::is_contained(node.readMemrefIds, memrefId) ||
        llvm::is_contained(node.writeMemrefIds, memrefId))
      return true;
  }
  for (const PolyhedralAccess &access : scop.accessInstances) {
    if (access.memrefId != memrefId)
      continue;
    if (!access.symbolNames.empty())
      return true;
  }
  return false;
}

static std::string classifyGuardForMemref(const PolyhedralScop &scop,
                                          unsigned memrefId) {
  bool anyGuard = false;
  bool anyUnconverted = false;
  bool allConverted = true;
  for (const PolyhedralAccess &access : scop.accessInstances) {
    if (access.memrefId != memrefId)
      continue;
    if (access.guardKind == GuardKind::None)
      continue;
    anyGuard = true;
    if (!accessGuardConverted(access)) {
      anyUnconverted = true;
      allConverted = false;
    }
  }
  if (!anyGuard)
    return "unguarded";
  if (anyUnconverted)
    return "unconverted_guard";
  if (allConverted)
    return "converted_guarded_access";
  return "unknown_guard";
}

static std::string classifyFootprintForMemref(
    const PolyhedralScop &scop, unsigned memrefId,
    llvm::ArrayRef<unsigned> footprintIds) {
  unsigned available = 0;
  unsigned unavailable = 0;
  for (unsigned fpId : footprintIds) {
    const PolyhedralAccessFootprint *fp = findFootprint(scop.accessFootprints, fpId);
    if (!fp)
      continue;
    if (fp->status == PolyhedralFootprintStatus::Available)
      ++available;
    else
      ++unavailable;
  }
  if (available >= 2 && unavailable == 0)
    return "available_multi_access";
  if (available > 0 && unavailable > 0)
    return "partial_available";
  if (unavailable > 0)
    return "unavailable";
  if (available == 1)
    return "single_access";
  return "unknown";
}

static std::string classifyReadConflict(
    const PolyhedralScop &scop, unsigned memrefId,
    llvm::ArrayRef<unsigned> readFootprintIds) {
  PolyhedralMemrefFanoutFootprintKind fanout =
      lookupMemrefFanoutFootprintKind(scop, memrefId);
  switch (fanout) {
  case PolyhedralMemrefFanoutFootprintKind::BroadcastCandidate:
    return "broadcast_candidate";
  case PolyhedralMemrefFanoutFootprintKind::PartitionedReadCandidate:
    return "partitioned_read_candidate";
  case PolyhedralMemrefFanoutFootprintKind::FanoutMaybe:
    return "read_unknown";
  case PolyhedralMemrefFanoutFootprintKind::Unknown:
    return "read_unknown";
  case PolyhedralMemrefFanoutFootprintKind::NotApplicable:
    break;
  }

  if (readFootprintIds.size() < 2)
    return "single_read";

  bool allDisjoint = true;
  bool anyEqual = false;
  bool anyOverlap = false;
  bool anyUnknown = false;
  for (unsigned i = 0; i < readFootprintIds.size(); ++i) {
    for (unsigned j = i + 1; j < readFootprintIds.size(); ++j) {
      PolyhedralFootprintOverlapKind kind =
          overlapBetween(scop.footprintOverlaps, readFootprintIds[i],
                         readFootprintIds[j]);
      if (kind == PolyhedralFootprintOverlapKind::Unknown)
        anyUnknown = true;
      else if (kind == PolyhedralFootprintOverlapKind::Equal)
        anyEqual = true;
      else if (overlapIsOverlapFamily(kind))
        anyOverlap = true;
      else if (!overlapIsDisjointFamily(kind))
        anyUnknown = true;
      if (!overlapIsDisjointFamily(kind))
        allDisjoint = false;
    }
  }
  if (anyUnknown)
    return "read_unknown";
  if (anyOverlap)
    return "read_overlap";
  if (anyEqual)
    return "broadcast_candidate";
  if (allDisjoint)
    return "partitioned_read_candidate";
  return "read_unknown";
}

static std::string classifyWriteConflict(
    const PolyhedralScop &scop, unsigned memrefId,
    llvm::ArrayRef<unsigned> writeFootprintIds, unsigned &wawBlockerCount) {
  wawBlockerCount = 0;
  unsigned wawExists = 0;
  unsigned wawUnknown = 0;
  for (const PolyhedralWawDiagnostic &diag : scop.wawDiagnostics) {
    if (static_cast<unsigned>(diag.memrefId) != memrefId)
      continue;
    if (diag.status == PolyhedralWawStatus::Exists) {
      ++wawExists;
      ++wawBlockerCount;
    } else if (diag.status == PolyhedralWawStatus::Unknown)
      ++wawUnknown;
  }
  if (wawExists > 0)
    return "waw_exists";
  if (writeFootprintIds.size() < 2)
    return "single_write";

  bool allDisjoint = true;
  bool anyOverlap = false;
  bool anyUnknown = false;
  for (unsigned i = 0; i < writeFootprintIds.size(); ++i) {
    for (unsigned j = i + 1; j < writeFootprintIds.size(); ++j) {
      PolyhedralFootprintOverlapKind kind =
          overlapBetween(scop.footprintOverlaps, writeFootprintIds[i],
                         writeFootprintIds[j]);
      if (kind == PolyhedralFootprintOverlapKind::Unknown)
        anyUnknown = true;
      else if (overlapIsOverlapFamily(kind))
        anyOverlap = true;
      if (!overlapIsDisjointFamily(kind))
        allDisjoint = false;
    }
  }
  if (wawUnknown > 0 && wawExists == 0)
    return "waw_unknown";
  if (anyOverlap)
    return "write_overlap";
  if (anyUnknown)
    return "write_unknown";
  if (allDisjoint)
    return "disjoint_writes";
  return "write_unknown";
}

static std::string classifyWawClass(unsigned memrefId,
                                    llvm::ArrayRef<PolyhedralWawDiagnostic> diags,
                                    llvm::SmallVectorImpl<unsigned> &relatedIds) {
  bool exists = false;
  bool unknown = false;
  bool suppressed = false;
  for (const PolyhedralWawDiagnostic &diag : diags) {
    if (static_cast<unsigned>(diag.memrefId) != memrefId)
      continue;
    appendUnique(relatedIds, diag.wawId);
    switch (diag.status) {
    case PolyhedralWawStatus::Exists:
      exists = true;
      break;
    case PolyhedralWawStatus::Unknown:
      unknown = true;
      break;
    case PolyhedralWawStatus::SuppressedByDisjointFootprint:
      suppressed = true;
      break;
    case PolyhedralWawStatus::Empty:
      break;
    }
  }
  if (exists)
    return "waw_exists";
  if (unknown)
    return "waw_unknown";
  if (suppressed)
    return "waw_suppressed_disjoint";
  return "no_waw";
}

static void collectReductionsForMemref(
    const PolyhedralScop &scop, unsigned memrefId,
    llvm::SmallVectorImpl<unsigned> &reductionIds, std::string &reductionClass) {
  bool anyBlocked = false;
  bool anyMaybe = false;
  bool anyIsolatable = false;
  for (const PolyhedralReductionCandidate &reduction : scop.reductions) {
    if (static_cast<unsigned>(reduction.memrefId) != memrefId)
      continue;
    appendUnique(reductionIds, reduction.reductionId);
    switch (reduction.legalityStatus) {
    case PolyhedralReductionLegalityStatus::Blocked:
      anyBlocked = true;
      break;
    case PolyhedralReductionLegalityStatus::MaybeIsolatable:
      anyMaybe = true;
      break;
    case PolyhedralReductionLegalityStatus::Isolatable:
      anyIsolatable = true;
      break;
    case PolyhedralReductionLegalityStatus::Unknown:
      break;
    }
  }
  if (reductionIds.empty()) {
    reductionClass = "none";
    return;
  }
  if (anyBlocked)
    reductionClass = "reduction_blocked";
  else if (anyMaybe)
    reductionClass = "reduction_maybe";
  else if (anyIsolatable)
    reductionClass = "reduction_isolatable";
  else
    reductionClass = "reduction_present";
}

#if STREAMHLS_ENABLE_POLYHEDRAL

static std::optional<int64_t> fixedDimConstant(isl_set *set, unsigned dim) {
  if (!set)
    return std::nullopt;
  isl_pw_aff *minPw = isl_set_dim_min(isl_set_copy(set), static_cast<int>(dim));
  isl_pw_aff *maxPw = isl_set_dim_max(isl_set_copy(set), static_cast<int>(dim));
  if (!minPw || !maxPw) {
    if (minPw)
      isl_pw_aff_free(minPw);
    if (maxPw)
      isl_pw_aff_free(maxPw);
    return std::nullopt;
  }
  if (!isl_pw_aff_is_cst(minPw) || !isl_pw_aff_is_cst(maxPw)) {
    isl_pw_aff_free(minPw);
    isl_pw_aff_free(maxPw);
    return std::nullopt;
  }
  isl_aff *minAff = isl_pw_aff_as_aff(minPw);
  isl_aff *maxAff = isl_pw_aff_as_aff(maxPw);
  if (!minAff || !maxAff) {
    if (minAff)
      isl_aff_free(minAff);
    if (maxAff)
      isl_aff_free(maxAff);
    return std::nullopt;
  }
  isl_val *minVal = isl_aff_get_constant_val(minAff);
  isl_val *maxVal = isl_aff_get_constant_val(maxAff);
  std::optional<int64_t> result;
  if (minVal && maxVal && isl_val_eq(minVal, maxVal) == isl_bool_true &&
      isl_val_is_int(minVal))
    result = isl_val_get_num_si(minVal);
  if (minVal)
    isl_val_free(minVal);
  if (maxVal)
    isl_val_free(maxVal);
  isl_aff_free(minAff);
  isl_aff_free(maxAff);
  return result;
}

static int inferPartitionDimFromFootprints(
    const PolyhedralScop &scop, unsigned memrefId,
    llvm::ArrayRef<unsigned> footprintIds,
    PolyhedralBankingPartitionKind &suggestedKind, std::string &note) {
  unsigned rank = memrefRank(scop, memrefId);
  if (rank == 0 || footprintIds.size() < 2) {
    note = "unable_to_infer_partition_dimension";
    suggestedKind = PolyhedralBankingPartitionKind::Unknown;
    return -1;
  }

  int bestDim = -1;
  for (unsigned dim = 0; dim < rank; ++dim) {
    llvm::SmallVector<int64_t, 8> constants;
    bool allFixed = true;
    for (unsigned fpId : footprintIds) {
      const PolyhedralAccessFootprint *fp =
          findFootprint(scop.accessFootprints, fpId);
      if (!fp || !fp->footprintSet.isValid()) {
        allFixed = false;
        break;
      }
      std::optional<int64_t> constant =
          fixedDimConstant(fp->footprintSet.get(), dim);
      if (!constant) {
        allFixed = false;
        break;
      }
      constants.push_back(*constant);
    }
    if (!allFixed || constants.size() < 2)
      continue;

    bool allDistinct = true;
    for (unsigned i = 0; i < constants.size(); ++i) {
      for (unsigned j = i + 1; j < constants.size(); ++j) {
        if (constants[i] == constants[j]) {
          allDistinct = false;
          break;
        }
      }
      if (!allDistinct)
        break;
    }
    if (allDistinct)
      bestDim = static_cast<int>(dim);
  }

  if (bestDim < 0) {
    note = "unable_to_infer_partition_dimension";
    suggestedKind = PolyhedralBankingPartitionKind::Unknown;
    return -1;
  }

  suggestedKind = PolyhedralBankingPartitionKind::Complete;
  note = "constant_slice_partition_dim";
  return bestDim;
}

#else

static int inferPartitionDimFromFootprints(
    const PolyhedralScop &scop, unsigned memrefId,
    llvm::ArrayRef<unsigned> footprintIds,
    PolyhedralBankingPartitionKind &suggestedKind, std::string &note) {
  (void)scop;
  (void)memrefId;
  (void)footprintIds;
  note = "isl_unavailable";
  suggestedKind = PolyhedralBankingPartitionKind::Unknown;
  return -1;
}

#endif

static PolyhedralArrayBankingDiagnostic
buildMemrefBankingDiagnostic(unsigned bankingId, unsigned memrefId,
                             const PolyhedralScop &scop,
                             const PolyhedralDataflowGraph &pdfg) {
  (void)pdfg;
  PolyhedralArrayBankingDiagnostic diag;
  diag.bankingId = bankingId;
  diag.memrefId = static_cast<int>(memrefId);

  llvm::SmallVector<unsigned, 16> readFootprintIds;
  llvm::SmallVector<unsigned, 16> writeFootprintIds;
  llvm::SmallVector<unsigned, 16> allFootprintIds;

  for (const PolyhedralAccess &access : scop.accessInstances) {
    if (access.memrefId != memrefId)
      continue;
    appendUnique(diag.relatedAccessInstanceIds, access.accessInstanceId);
  }

  for (const PolyhedralAccessFootprint &fp : scop.accessFootprints) {
    if (static_cast<unsigned>(fp.memrefId) != memrefId)
      continue;
    appendUnique(diag.relatedFootprintIds, fp.footprintId);
    appendUnique(allFootprintIds, fp.footprintId);
    if (fp.kind == PolyhedralFootprintKind::Read)
      appendUnique(readFootprintIds, fp.footprintId);
    else if (fp.kind == PolyhedralFootprintKind::Write)
      appendUnique(writeFootprintIds, fp.footprintId);
  }

  if (diag.relatedAccessInstanceIds.size() < 2) {
    diag.status = PolyhedralBankingLegalityStatus::Unknown;
    diag.blockerClass = "single_access_memref";
    diag.reason = "array banking unknown: fewer than two accesses on memref";
    return diag;
  }

  diag.guardClass = classifyGuardForMemref(scop, memrefId);
  diag.footprintClass =
      classifyFootprintForMemref(scop, memrefId, diag.relatedFootprintIds);
  diag.readConflictClass =
      classifyReadConflict(scop, memrefId, readFootprintIds);
  unsigned wawBlockers = 0;
  diag.writeConflictClass = classifyWriteConflict(
      scop, memrefId, writeFootprintIds, wawBlockers);
  diag.wawClass =
      classifyWawClass(memrefId, scop.wawDiagnostics, diag.relatedWawDiagnosticIds);
  collectReductionsForMemref(scop, memrefId, diag.relatedReductionIds,
                             diag.reductionClass);

  std::string dimNote;
  diag.suggestedDim = inferPartitionDimFromFootprints(
      scop, memrefId, allFootprintIds, diag.suggestedKind, dimNote);

  bool symbolicBounds = memrefHasSymbolicBounds(scop, memrefId);
  bool hasUnconvertedGuard = diag.guardClass == "unconverted_guard";
  bool wawExists = diag.writeConflictClass == "waw_exists" ||
                   diag.wawClass == "waw_exists";
  bool writeOverlap = diag.writeConflictClass == "write_overlap";
  bool writeUnknown = diag.writeConflictClass == "write_unknown" ||
                      diag.writeConflictClass == "waw_unknown";
  bool reductionBlocked = diag.reductionClass == "reduction_blocked";
  bool reductionMaybe = diag.reductionClass == "reduction_maybe";
  bool dimInferred = diag.suggestedDim >= 0;
  bool footprintsDisjoint =
      diag.writeConflictClass == "disjoint_writes" ||
      (writeFootprintIds.size() >= 2 && !writeOverlap && !wawExists);
  bool guardedConverted = diag.guardClass == "converted_guarded_access";

  if (hasUnconvertedGuard) {
    diag.status = PolyhedralBankingLegalityStatus::Blocked;
    diag.blockerClass = "unconverted_guard";
    diag.reason =
        "array banking blocked: unconverted guard on memref access";
    return diag;
  }

  if (wawExists || writeOverlap) {
    diag.status = PolyhedralBankingLegalityStatus::Blocked;
    diag.blockerClass =
        wawExists ? "waw_exists" : "overlapping_write_footprint";
    diag.reason =
        wawExists
            ? "array banking blocked: schedule-filtered WAW exists across "
              "overlapping write footprints; schedule_source=" + scop.scheduleSource
            : "array banking blocked: overlapping write footprints";
    return diag;
  }

  if (reductionBlocked) {
    diag.status = PolyhedralBankingLegalityStatus::Blocked;
    diag.blockerClass = "reduction_blocked";
    diag.reason =
        "array banking blocked: reduction legality blocked on same memref";
    return diag;
  }

  if (symbolicBounds) {
    diag.status = PolyhedralBankingLegalityStatus::MaybeBankable;
    diag.blockerClass = "symbolic_bounds";
    diag.reason =
        "array banking maybe_bankable: symbolic bounds require conservative "
        "banking";
    if (dimInferred)
      diag.reason += "; dim=" + std::to_string(diag.suggestedDim) + " inferred";
    return diag;
  }

  if (guardedConverted) {
    diag.status = PolyhedralBankingLegalityStatus::MaybeBankable;
    diag.blockerClass = "predicate_aware_memory_planning";
    diag.reason =
        "array banking maybe_bankable: guard converted; narrowed footprint "
        "banks";
    if (dimInferred)
      diag.reason += "; dim=" + std::to_string(diag.suggestedDim);
    return diag;
  }

  if (reductionMaybe) {
    diag.status = PolyhedralBankingLegalityStatus::MaybeBankable;
    diag.blockerClass = "reduction_interaction";
    diag.reason =
        "array banking maybe_bankable: array-backed reduction interaction on "
        "memref";
    return diag;
  }

  if (writeUnknown) {
    diag.status = PolyhedralBankingLegalityStatus::MaybeBankable;
    diag.blockerClass = "write_conflict_unknown";
    diag.reason =
        "array banking maybe_bankable: write footprint conflict unknown";
    return diag;
  }

  if (dimInferred && footprintsDisjoint &&
      diag.footprintClass == "available_multi_access" &&
      diag.wawClass != "waw_unknown") {
    diag.status = PolyhedralBankingLegalityStatus::Bankable;
    diag.blockerClass = "none";
    diag.reason = "array banking bankable on M" + std::to_string(memrefId) +
                  " dim=" + std::to_string(diag.suggestedDim) +
                  ": disjoint constant-slice footprints; no WAW exists";
    return diag;
  }

  if (diag.readConflictClass == "partitioned_read_candidate" &&
      footprintsDisjoint) {
    diag.status = PolyhedralBankingLegalityStatus::MaybeBankable;
    diag.blockerClass = "partition_dim_partial";
    diag.reason =
        dimInferred
            ? "array banking maybe_bankable: partitioned reads with disjoint "
              "footprints; dim=" +
                  std::to_string(diag.suggestedDim)
            : "array banking maybe_bankable: partitioned reads disjoint; " +
                  dimNote;
    return diag;
  }

  if (diag.readConflictClass == "broadcast_candidate") {
    diag.status = PolyhedralBankingLegalityStatus::MaybeBankable;
    diag.blockerClass = "broadcast_not_partitioned";
    diag.reason =
        "array banking maybe_bankable: equal read footprints; broadcast "
        "candidate not banked";
    return diag;
  }

  diag.status = PolyhedralBankingLegalityStatus::MaybeBankable;
  diag.blockerClass = "partial_evidence";
  diag.reason =
      "array banking maybe_bankable: multi-access memref; isolation proof "
      "incomplete";
  return diag;
}

} // namespace

llvm::SmallVector<PolyhedralArrayBankingDiagnostic, 8>
mlir::streamhls::polyhedral::detectArrayBankingDiagnostics(
    const PolyhedralScop &scop, const PolyhedralDataflowGraph &pdfg) {
  llvm::SmallVector<PolyhedralArrayBankingDiagnostic, 8> diagnostics;
  llvm::DenseSet<unsigned> memrefsWithMultipleAccesses;

  llvm::DenseMap<unsigned, unsigned> accessCountByMemref;
  for (const PolyhedralAccess &access : scop.accessInstances)
  ++accessCountByMemref[access.memrefId];

  for (const auto &entry : accessCountByMemref) {
    if (entry.second >= 2)
      memrefsWithMultipleAccesses.insert(entry.first);
  }

  unsigned nextId = 0;
  for (unsigned memrefId : memrefsWithMultipleAccesses) {
    diagnostics.push_back(
        buildMemrefBankingDiagnostic(nextId++, memrefId, scop, pdfg));
  }
  return diagnostics;
}

PolyhedralArrayBankingSummary
mlir::streamhls::polyhedral::summarizeArrayBankingDiagnostics(
    llvm::ArrayRef<PolyhedralArrayBankingDiagnostic> diagnostics) {
  PolyhedralArrayBankingSummary summary;
  summary.arrayBankingCandidateCount = diagnostics.size();
  for (const PolyhedralArrayBankingDiagnostic &diag : diagnostics) {
    switch (diag.status) {
    case PolyhedralBankingLegalityStatus::Bankable:
      ++summary.arrayBankingBankableCount;
      break;
    case PolyhedralBankingLegalityStatus::MaybeBankable:
      ++summary.arrayBankingMaybeCount;
      break;
    case PolyhedralBankingLegalityStatus::Blocked:
      ++summary.arrayBankingBlockedCount;
      break;
    case PolyhedralBankingLegalityStatus::Unknown:
      ++summary.arrayBankingUnknownCount;
      break;
    }
    if (diag.suggestedDim >= 0)
      ++summary.arrayBankingDimInferredCount;
    if (diag.blockerClass == "waw_exists" ||
        diag.writeConflictClass == "waw_exists")
      ++summary.arrayBankingWawBlockerCount;
    if (diag.blockerClass == "unconverted_guard")
      ++summary.arrayBankingGuardBlockerCount;
    if (!diag.relatedReductionIds.empty())
      ++summary.arrayBankingReductionInteractionCount;
  }
  return summary;
}

void mlir::streamhls::polyhedral::applyArrayBankingFeatures(
    PolyhedralDataflowFeatures &features,
    const PolyhedralArrayBankingSummary &summary) {
  features.arrayBankingCandidateCount = summary.arrayBankingCandidateCount;
  features.arrayBankingBankableCount = summary.arrayBankingBankableCount;
  features.arrayBankingMaybeCount = summary.arrayBankingMaybeCount;
  features.arrayBankingBlockedCount = summary.arrayBankingBlockedCount;
  features.arrayBankingUnknownCount = summary.arrayBankingUnknownCount;
  features.arrayBankingDimInferredCount = summary.arrayBankingDimInferredCount;
  features.arrayBankingWawBlockerCount = summary.arrayBankingWawBlockerCount;
  features.arrayBankingGuardBlockerCount = summary.arrayBankingGuardBlockerCount;
  features.arrayBankingReductionInteractionCount =
      summary.arrayBankingReductionInteractionCount;
}

void mlir::streamhls::polyhedral::applyArrayBankingDseFeatures(
    PolyhedralDseFeatures &dse, const PolyhedralArrayBankingSummary &summary) {
  dse.arrayBankingCandidateCount = summary.arrayBankingCandidateCount;
  dse.arrayBankingBankableCount = summary.arrayBankingBankableCount;
  dse.arrayBankingMaybeCount = summary.arrayBankingMaybeCount;
  dse.arrayBankingBlockedCount = summary.arrayBankingBlockedCount;
  dse.arrayBankingUnknownCount = summary.arrayBankingUnknownCount;
  dse.arrayBankingDimInferredCount = summary.arrayBankingDimInferredCount;
  dse.arrayBankingWawBlockerCount = summary.arrayBankingWawBlockerCount;
  dse.arrayBankingGuardBlockerCount = summary.arrayBankingGuardBlockerCount;
  dse.arrayBankingReductionInteractionCount =
      summary.arrayBankingReductionInteractionCount;
}
