#include "streamhls/Analysis/Polyhedral/PolyhedralAccessFootprint.h"

#include "streamhls/Analysis/Polyhedral/IslConversion.h"
#include "streamhls/Analysis/Polyhedral/IslCtxOwner.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralWawDiagnostics.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralPartition.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralScop.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"

#if STREAMHLS_ENABLE_POLYHEDRAL
#include "isl/map.h"
#include "isl/set.h"
#endif

#include <cstdlib>

using namespace mlir::streamhls::polyhedral;

const char *mlir::streamhls::polyhedral::stringifyFootprintStatus(
    PolyhedralFootprintStatus status) {
  switch (status) {
  case PolyhedralFootprintStatus::Available:
    return "available";
  case PolyhedralFootprintStatus::Unavailable:
    return "unavailable";
  }
  return "unavailable";
}

const char *mlir::streamhls::polyhedral::stringifyFootprintKind(
    PolyhedralFootprintKind kind) {
  switch (kind) {
  case PolyhedralFootprintKind::Read:
    return "read";
  case PolyhedralFootprintKind::Write:
    return "write";
  case PolyhedralFootprintKind::ReadWrite:
    return "read_write";
  case PolyhedralFootprintKind::Unknown:
    return "unknown";
  }
  return "unknown";
}

const char *mlir::streamhls::polyhedral::stringifyFootprintOverlapKind(
    PolyhedralFootprintOverlapKind kind) {
  switch (kind) {
  case PolyhedralFootprintOverlapKind::Disjoint:
    return "disjoint";
  case PolyhedralFootprintOverlapKind::Equal:
    return "equal";
  case PolyhedralFootprintOverlapKind::Overlaps:
    return "overlaps";
  case PolyhedralFootprintOverlapKind::Contains:
    return "contains";
  case PolyhedralFootprintOverlapKind::Unknown:
    return "unknown";
  }
  return "unknown";
}

const char *mlir::streamhls::polyhedral::stringifyMemrefWawHazardStatus(
    PolyhedralMemrefWawHazardStatus status) {
  switch (status) {
  case PolyhedralMemrefWawHazardStatus::NoMultiWriter:
    return "no_multi_writer";
  case PolyhedralMemrefWawHazardStatus::SuppressedByDisjointFootprints:
    return "suppressed_by_disjoint_footprints";
  case PolyhedralMemrefWawHazardStatus::HazardOverlap:
    return "hazard_overlap";
  case PolyhedralMemrefWawHazardStatus::HazardUnknownConservative:
    return "hazard_unknown_conservative";
  }
  return "hazard_unknown_conservative";
}

const char *mlir::streamhls::polyhedral::stringifyMemrefFanoutFootprintKind(
    PolyhedralMemrefFanoutFootprintKind kind) {
  switch (kind) {
  case PolyhedralMemrefFanoutFootprintKind::NotApplicable:
    return "not_applicable";
  case PolyhedralMemrefFanoutFootprintKind::BroadcastCandidate:
    return "broadcast_candidate";
  case PolyhedralMemrefFanoutFootprintKind::PartitionedReadCandidate:
    return "partitioned_read_candidate";
  case PolyhedralMemrefFanoutFootprintKind::FanoutMaybe:
    return "fanout_maybe";
  case PolyhedralMemrefFanoutFootprintKind::Unknown:
    return "unknown";
  }
  return "unknown";
}

#if STREAMHLS_ENABLE_POLYHEDRAL

OwnedIslSet::OwnedIslSet(isl_set *set) : set(set) {}

OwnedIslSet::OwnedIslSet(OwnedIslSet &&other) noexcept : set(other.set) {
  other.set = nullptr;
}

OwnedIslSet &OwnedIslSet::operator=(OwnedIslSet &&other) noexcept {
  if (this != &other) {
    if (set)
      isl_set_free(set);
    set = other.set;
    other.set = nullptr;
  }
  return *this;
}

OwnedIslSet::~OwnedIslSet() {
  if (set)
    isl_set_free(set);
}

namespace {

static std::string islSetToOwnedString(isl_set *set) {
  if (!set)
    return unavailableIslText("null set");
  char *cstr = isl_set_to_str(set);
  std::string result = cstr ? cstr : unavailableIslText("isl_set_to_str failed");
  free(cstr);
  return result;
}

static bool islBoolIsTrue(isl_bool value) { return value == isl_bool_true; }

static PolyhedralFootprintOverlapKind classifyFootprintOverlap(isl_set *lhs,
                                                               isl_set *rhs,
                                                               std::string &reason) {
  isl_set *lhsCopy = isl_set_copy(lhs);
  isl_set *rhsCopy = isl_set_copy(rhs);
  isl_set *inter = isl_set_intersect(lhsCopy, rhsCopy);
  if (!inter) {
    reason = "isl_set_intersect failed";
    return PolyhedralFootprintOverlapKind::Unknown;
  }

  if (isl_set_is_empty(inter)) {
    isl_set_free(inter);
    reason = "empty intersection => disjoint";
    return PolyhedralFootprintOverlapKind::Disjoint;
  }
  isl_set_free(inter);

  isl_bool equal = isl_set_is_equal(lhs, rhs);
  if (equal == isl_bool_error) {
    reason = "isl_set_is_equal failed";
    return PolyhedralFootprintOverlapKind::Unknown;
  }
  if (islBoolIsTrue(equal)) {
    reason = "mutually equal sets";
    return PolyhedralFootprintOverlapKind::Equal;
  }

  isl_set *rhsMinusLhs =
      isl_set_subtract(isl_set_copy(rhs), isl_set_copy(lhs));
  if (!rhsMinusLhs) {
    reason = "isl_set_subtract failed";
    return PolyhedralFootprintOverlapKind::Unknown;
  }
  bool lhsContainsRhs = isl_set_is_empty(rhsMinusLhs);
  isl_set_free(rhsMinusLhs);

  isl_set *lhsMinusRhs =
      isl_set_subtract(isl_set_copy(lhs), isl_set_copy(rhs));
  if (!lhsMinusRhs) {
    reason = "isl_set_subtract failed";
    return PolyhedralFootprintOverlapKind::Unknown;
  }
  bool rhsContainsLhs = isl_set_is_empty(lhsMinusRhs);
  isl_set_free(lhsMinusRhs);

  if (lhsContainsRhs || rhsContainsLhs) {
    reason = lhsContainsRhs ? "lhs contains rhs" : "rhs contains lhs";
    return PolyhedralFootprintOverlapKind::Contains;
  }

  reason = "non-empty intersection without containment";
  return PolyhedralFootprintOverlapKind::Overlaps;
}

} // namespace

#endif // STREAMHLS_ENABLE_POLYHEDRAL

namespace {

static bool isAvailableRelationText(llvm::StringRef text) {
  return !text.empty() && !text.starts_with("<unavailable");
}

static PolyhedralFootprintKind accessKindToFootprintKind(AccessKind kind) {
  switch (kind) {
  case AccessKind::Read:
    return PolyhedralFootprintKind::Read;
  case AccessKind::MustWrite:
  case AccessKind::MayWrite:
    return PolyhedralFootprintKind::Write;
  }
  return PolyhedralFootprintKind::Unknown;
}

static bool overlapKindIsOverlapFamily(PolyhedralFootprintOverlapKind kind) {
  switch (kind) {
  case PolyhedralFootprintOverlapKind::Equal:
  case PolyhedralFootprintOverlapKind::Overlaps:
  case PolyhedralFootprintOverlapKind::Contains:
    return true;
  default:
    return false;
  }
}

static unsigned countWritersForMemref(const PolyhedralDataflowGraph &pdfg,
                                      unsigned memrefId) {
  unsigned count = 0;
  for (const PolyhedralDataflowNode &node : pdfg.nodes) {
    if (llvm::is_contained(node.writeMemrefIds, memrefId))
      ++count;
  }
  return count;
}

} // namespace

void mlir::streamhls::polyhedral::buildAccessFootprints(PolyhedralScop &scop,
                                                        IslCtxOwner &ctxOwner) {
  scop.accessFootprints.clear();
  unsigned nextId = 0;

  for (const PolyhedralAccess &access : scop.accessInstances) {
    PolyhedralAccessFootprint fp;
    fp.footprintId = nextId++;
    fp.accessInstanceId = access.accessInstanceId;
    fp.stmtId = access.stmtId;
    fp.memrefId = static_cast<int>(access.memrefId);
    fp.kind = accessKindToFootprintKind(access.kind);

    if (access.guardKind != GuardKind::None &&
        access.guardToDomainStatus != GuardToDomainStatus::Converted) {
      fp.status = PolyhedralFootprintStatus::Unavailable;
      fp.reason = access.guardToDomainReason.empty()
                      ? "guarded access footprint unavailable"
                      : access.guardToDomainReason;
      scop.accessFootprints.push_back(std::move(fp));
      continue;
    }

#if STREAMHLS_ENABLE_POLYHEDRAL
    if (!ctxOwner.get()) {
      fp.status = PolyhedralFootprintStatus::Unavailable;
      fp.reason = "isl_ctx unavailable";
      scop.accessFootprints.push_back(std::move(fp));
      continue;
    }

    llvm::StringRef relText = access.islRelationText;
    if (!isAvailableRelationText(relText))
      relText = access.relationText;
    if (!isAvailableRelationText(relText)) {
      fp.status = PolyhedralFootprintStatus::Unavailable;
      fp.reason = "access relation unavailable";
      scop.accessFootprints.push_back(std::move(fp));
      continue;
    }

    isl_map *map = isl_map_read_from_str(ctxOwner.get(), relText.str().c_str());
    if (!map) {
      fp.status = PolyhedralFootprintStatus::Unavailable;
      fp.reason = "isl_map_read_from_str failed";
      scop.accessFootprints.push_back(std::move(fp));
      continue;
    }

    isl_set *range = isl_map_range(map);
    if (!range) {
      fp.status = PolyhedralFootprintStatus::Unavailable;
      fp.reason = "isl_map_range failed";
      scop.accessFootprints.push_back(std::move(fp));
      continue;
    }

    fp.footprintSet = OwnedIslSet(range);
    fp.footprintText = islSetToOwnedString(range);
    fp.status = PolyhedralFootprintStatus::Available;
    fp.reason = "isl_map_range(access relation)";
    scop.accessFootprints.push_back(std::move(fp));
#else
    fp.status = PolyhedralFootprintStatus::Unavailable;
    fp.reason = "STREAMHLS_ENABLE_POLYHEDRAL=OFF";
    scop.accessFootprints.push_back(std::move(fp));
#endif
  }
}

void mlir::streamhls::polyhedral::buildFootprintOverlaps(PolyhedralScop &scop) {
  scop.footprintOverlaps.clear();
  unsigned nextOverlapId = 0;

  llvm::DenseMap<int, llvm::SmallVector<unsigned, 8>> footprintsByMemref;
  for (const PolyhedralAccessFootprint &fp : scop.accessFootprints) {
    if (fp.status != PolyhedralFootprintStatus::Available)
      continue;
    footprintsByMemref[fp.memrefId].push_back(fp.footprintId);
  }

  auto findFootprint = [&](unsigned id) -> const PolyhedralAccessFootprint * {
    for (const PolyhedralAccessFootprint &fp : scop.accessFootprints)
      if (fp.footprintId == id)
        return &fp;
    return nullptr;
  };

  for (const auto &entry : footprintsByMemref) {
    llvm::ArrayRef<unsigned> ids = entry.second;
    for (unsigned i = 0; i < ids.size(); ++i) {
      for (unsigned j = i + 1; j < ids.size(); ++j) {
        const PolyhedralAccessFootprint *lhs = findFootprint(ids[i]);
        const PolyhedralAccessFootprint *rhs = findFootprint(ids[j]);
        PolyhedralFootprintOverlap overlap;
        overlap.overlapId = nextOverlapId++;
        overlap.memrefId = entry.first;
        overlap.lhsFootprintId = ids[i];
        overlap.rhsFootprintId = ids[j];

#if STREAMHLS_ENABLE_POLYHEDRAL
        if (!lhs || !rhs || !lhs->footprintSet.isValid() ||
            !rhs->footprintSet.isValid()) {
          overlap.kind = PolyhedralFootprintOverlapKind::Unknown;
          overlap.reason = "footprint set unavailable";
        } else {
          overlap.kind = classifyFootprintOverlap(lhs->footprintSet.get(),
                                                  rhs->footprintSet.get(),
                                                  overlap.reason);
        }
#else
        overlap.kind = PolyhedralFootprintOverlapKind::Unknown;
        overlap.reason = "STREAMHLS_ENABLE_POLYHEDRAL=OFF";
#endif
        scop.footprintOverlaps.push_back(std::move(overlap));
      }
    }
  }
}

void mlir::streamhls::polyhedral::computeFootprintDiagnostics(
    PolyhedralScop &scop) {
  PolyhedralFootprintDiagnostics &diag = scop.footprintDiagnostics;
  diag = PolyhedralFootprintDiagnostics{};

  diag.footprintCount = scop.accessFootprints.size();
  for (const PolyhedralAccessFootprint &fp : scop.accessFootprints) {
    if (fp.status != PolyhedralFootprintStatus::Available)
      ++diag.unavailableFootprintCount;
  }

  auto findFootprint = [&](unsigned id) -> const PolyhedralAccessFootprint * {
    for (const PolyhedralAccessFootprint &fp : scop.accessFootprints)
      if (fp.footprintId == id)
        return &fp;
    return nullptr;
  };

  for (const PolyhedralFootprintOverlap &overlap : scop.footprintOverlaps) {
    ++diag.overlapPairCount;
    switch (overlap.kind) {
    case PolyhedralFootprintOverlapKind::Disjoint:
      ++diag.disjointOverlapPairCount;
      break;
    case PolyhedralFootprintOverlapKind::Equal:
      ++diag.equalOverlapPairCount;
      break;
    case PolyhedralFootprintOverlapKind::Overlaps:
      ++diag.overlapsOverlapPairCount;
      break;
    case PolyhedralFootprintOverlapKind::Contains:
      ++diag.containsOverlapPairCount;
      break;
    case PolyhedralFootprintOverlapKind::Unknown:
      ++diag.unknownOverlapPairCount;
      break;
    }

    const PolyhedralAccessFootprint *lhs = findFootprint(overlap.lhsFootprintId);
    const PolyhedralAccessFootprint *rhs = findFootprint(overlap.rhsFootprintId);
    if (!lhs || !rhs)
      continue;
    if (lhs->kind != PolyhedralFootprintKind::Write ||
        rhs->kind != PolyhedralFootprintKind::Write)
      continue;

    ++diag.writeFootprintPairCount;
    switch (overlap.kind) {
    case PolyhedralFootprintOverlapKind::Disjoint:
      ++diag.writeFootprintDisjointPairCount;
      break;
    case PolyhedralFootprintOverlapKind::Equal:
    case PolyhedralFootprintOverlapKind::Overlaps:
    case PolyhedralFootprintOverlapKind::Contains:
      ++diag.writeFootprintOverlapPairCount;
      break;
    case PolyhedralFootprintOverlapKind::Unknown:
      ++diag.writeFootprintUnknownPairCount;
      break;
    }
  }

  llvm::DenseMap<int, llvm::SmallVector<unsigned, 8>> writeFootprintsByMemref;
  llvm::DenseMap<int, llvm::SmallVector<unsigned, 8>> readFootprintsByMemref;
  for (const PolyhedralAccessFootprint &fp : scop.accessFootprints) {
    if (fp.status != PolyhedralFootprintStatus::Available)
      continue;
    if (fp.kind == PolyhedralFootprintKind::Write)
      writeFootprintsByMemref[fp.memrefId].push_back(fp.footprintId);
    else if (fp.kind == PolyhedralFootprintKind::Read)
      readFootprintsByMemref[fp.memrefId].push_back(fp.footprintId);
  }

  auto overlapBetween = [&](unsigned lhsId, unsigned rhsId)
      -> PolyhedralFootprintOverlapKind {
    for (const PolyhedralFootprintOverlap &overlap : scop.footprintOverlaps) {
      if ((overlap.lhsFootprintId == lhsId &&
           overlap.rhsFootprintId == rhsId) ||
          (overlap.lhsFootprintId == rhsId &&
           overlap.rhsFootprintId == lhsId))
        return overlap.kind;
    }
    return PolyhedralFootprintOverlapKind::Unknown;
  };

  for (const auto &entry : writeFootprintsByMemref) {
    llvm::ArrayRef<unsigned> ids = entry.second;
    if (ids.size() < 2)
      continue;

    PolyhedralMemrefWawHazardRefinement refinement;
    refinement.memrefId = static_cast<unsigned>(entry.first);

    bool allDisjoint = true;
    bool anyOverlap = false;
    bool anyUnknown = false;

    for (unsigned i = 0; i < ids.size(); ++i) {
      for (unsigned j = i + 1; j < ids.size(); ++j) {
        PolyhedralFootprintOverlapKind kind = overlapBetween(ids[i], ids[j]);
        if (kind == PolyhedralFootprintOverlapKind::Unknown)
          anyUnknown = true;
        else if (overlapKindIsOverlapFamily(kind))
          anyOverlap = true;
        else if (kind != PolyhedralFootprintOverlapKind::Disjoint)
          anyUnknown = true;
        if (kind != PolyhedralFootprintOverlapKind::Disjoint)
          allDisjoint = false;
      }
    }

    if (anyUnknown) {
      refinement.status =
          PolyhedralMemrefWawHazardStatus::HazardUnknownConservative;
      refinement.reason =
          "write footprint overlap unknown; conservative structural WAW hazard";
      ++diag.wawHazardKeptByOverlapFootprintCount;
    } else if (anyOverlap) {
      refinement.status = PolyhedralMemrefWawHazardStatus::HazardOverlap;
      refinement.reason =
          "write footprints overlap/equal/contains; keep structural WAW hazard";
      ++diag.wawHazardKeptByOverlapFootprintCount;
    } else if (allDisjoint) {
      refinement.status =
          PolyhedralMemrefWawHazardStatus::SuppressedByDisjointFootprints;
      refinement.reason =
          "footprint-disjoint structural hazard suppression; "
          "schedule-filtered WAW empty/suppressed";
      ++diag.wawHazardSuppressedByDisjointFootprintCount;
    } else {
      refinement.status =
          PolyhedralMemrefWawHazardStatus::HazardUnknownConservative;
      refinement.reason =
          "write footprint classification incomplete; conservative hazard";
      ++diag.wawHazardKeptByOverlapFootprintCount;
    }

    diag.wawRefinements.push_back(std::move(refinement));
  }

  for (const auto &entry : readFootprintsByMemref) {
    llvm::ArrayRef<unsigned> ids = entry.second;
    PolyhedralMemrefFanoutFootprintRefinement refinement;
    refinement.memrefId = static_cast<unsigned>(entry.first);

    if (ids.size() < 2) {
      refinement.kind = PolyhedralMemrefFanoutFootprintKind::NotApplicable;
      refinement.reason = "single read footprint";
      diag.fanoutRefinements.push_back(std::move(refinement));
      continue;
    }

    bool allEqual = true;
    bool allDisjoint = true;
    bool anyUnknown = false;
    bool anyOverlapFamily = false;

    for (unsigned i = 0; i < ids.size(); ++i) {
      for (unsigned j = i + 1; j < ids.size(); ++j) {
        PolyhedralFootprintOverlapKind kind = overlapBetween(ids[i], ids[j]);
        if (kind == PolyhedralFootprintOverlapKind::Unknown)
          anyUnknown = true;
        else if (kind == PolyhedralFootprintOverlapKind::Equal)
          allDisjoint = false;
        else if (kind == PolyhedralFootprintOverlapKind::Disjoint)
          allEqual = false;
        else {
          anyOverlapFamily = true;
          allEqual = false;
          allDisjoint = false;
        }
      }
    }

    if (anyUnknown) {
      refinement.kind = PolyhedralMemrefFanoutFootprintKind::Unknown;
      refinement.reason =
          "read footprint overlap unknown; no high-confidence fanout claim";
      ++diag.unknownReadFootprintFanoutCount;
    } else if (allEqual) {
      refinement.kind = PolyhedralMemrefFanoutFootprintKind::BroadcastCandidate;
      refinement.reason = "equal read footprints across consumers";
      ++diag.equalReadFootprintBroadcastCount;
    } else if (allDisjoint) {
      refinement.kind =
          PolyhedralMemrefFanoutFootprintKind::PartitionedReadCandidate;
      refinement.reason = "pairwise disjoint read footprints";
      ++diag.disjointReadFootprintPartitionCandidateCount;
    } else if (anyOverlapFamily) {
      refinement.kind = PolyhedralMemrefFanoutFootprintKind::FanoutMaybe;
      refinement.reason = "overlapping read footprints";
      ++diag.overlapReadFootprintFanoutCount;
    } else {
      refinement.kind = PolyhedralMemrefFanoutFootprintKind::FanoutMaybe;
      refinement.reason = "mixed read footprint overlap";
      ++diag.overlapReadFootprintFanoutCount;
    }

    diag.fanoutRefinements.push_back(std::move(refinement));
  }
}

bool mlir::streamhls::polyhedral::memrefHasFootprintRefinedWawHazard(
    const PolyhedralScop &scop, const PolyhedralDataflowGraph &pdfg,
    unsigned memrefId) {
  if (!scop.wawDiagnostics.empty())
    return memrefHasScheduleFilteredWawHazard(scop, memrefId);

  if (countWritersForMemref(pdfg, memrefId) <= 1)
    return false;

  for (const PolyhedralMemrefWawHazardRefinement &refinement :
       scop.footprintDiagnostics.wawRefinements) {
    if (refinement.memrefId != memrefId)
      continue;
    if (refinement.status ==
        PolyhedralMemrefWawHazardStatus::SuppressedByDisjointFootprints)
      return false;
    return true;
  }

  return countWritersForMemref(pdfg, memrefId) > 1;
}

PolyhedralMemrefFanoutFootprintKind
mlir::streamhls::polyhedral::lookupMemrefFanoutFootprintKind(
    const PolyhedralScop &scop, unsigned memrefId) {
  for (const PolyhedralMemrefFanoutFootprintRefinement &refinement :
       scop.footprintDiagnostics.fanoutRefinements) {
    if (refinement.memrefId == memrefId)
      return refinement.kind;
  }
  return PolyhedralMemrefFanoutFootprintKind::NotApplicable;
}

void mlir::streamhls::polyhedral::applyFootprintFeatures(
    PolyhedralDataflowFeatures &features, const PolyhedralScop &scop) {
  const PolyhedralFootprintDiagnostics &diag = scop.footprintDiagnostics;
  features.footprintCount = diag.footprintCount;
  features.unavailableFootprintCount = diag.unavailableFootprintCount;
  features.writeFootprintPairCount = diag.writeFootprintPairCount;
  features.writeFootprintDisjointPairCount =
      diag.writeFootprintDisjointPairCount;
  features.writeFootprintOverlapPairCount = diag.writeFootprintOverlapPairCount;
  features.writeFootprintUnknownPairCount = diag.writeFootprintUnknownPairCount;
  features.wawHazardSuppressedByDisjointFootprintCount =
      diag.wawHazardSuppressedByDisjointFootprintCount;
  features.wawHazardKeptByOverlapFootprintCount =
      diag.wawHazardKeptByOverlapFootprintCount;
  features.equalReadFootprintBroadcastCount =
      diag.equalReadFootprintBroadcastCount;
  features.disjointReadFootprintPartitionCandidateCount =
      diag.disjointReadFootprintPartitionCandidateCount;
  features.overlapReadFootprintFanoutCount =
      diag.overlapReadFootprintFanoutCount;
  features.unknownReadFootprintFanoutCount =
      diag.unknownReadFootprintFanoutCount;
}

void mlir::streamhls::polyhedral::applyFootprintDseFeatures(
    PolyhedralDseFeatures &dse, const PolyhedralScop &scop) {
  const PolyhedralFootprintDiagnostics &diag = scop.footprintDiagnostics;
  dse.footprintCount = diag.footprintCount;
  dse.writeFootprintDisjointPairCount = diag.writeFootprintDisjointPairCount;
  dse.writeFootprintOverlapPairCount = diag.writeFootprintOverlapPairCount;
  dse.wawHazardSuppressedByDisjointFootprintCount =
      diag.wawHazardSuppressedByDisjointFootprintCount;
  dse.equalReadFootprintBroadcastCount = diag.equalReadFootprintBroadcastCount;
  dse.disjointReadFootprintPartitionCandidateCount =
      diag.disjointReadFootprintPartitionCandidateCount;
}
