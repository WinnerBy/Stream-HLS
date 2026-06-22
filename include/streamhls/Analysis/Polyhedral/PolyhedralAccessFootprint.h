#ifndef STREAMHLS_ANALYSIS_POLYHEDRAL_ACCESS_FOOTPRINT_H
#define STREAMHLS_ANALYSIS_POLYHEDRAL_ACCESS_FOOTPRINT_H

#include "streamhls/Analysis/Polyhedral/PolyhedralAccess.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralDataflowGraph.h"
#include "streamhls/Analysis/Polyhedral/PolyhedralPartition.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"

#include <string>

#if STREAMHLS_ENABLE_POLYHEDRAL
struct isl_set;
#endif

namespace mlir {
namespace streamhls {
namespace polyhedral {

class IslCtxOwner;
struct PolyhedralScop;

enum class PolyhedralFootprintStatus {
  Available,
  Unavailable,
};

enum class PolyhedralFootprintKind {
  Read,
  Write,
  ReadWrite,
  Unknown,
};

enum class PolyhedralFootprintOverlapKind {
  Disjoint,
  Equal,
  Overlaps,
  Contains,
  Unknown,
};

enum class PolyhedralMemrefWawHazardStatus {
  NoMultiWriter,
  SuppressedByDisjointFootprints,
  HazardOverlap,
  HazardUnknownConservative,
};

enum class PolyhedralMemrefFanoutFootprintKind {
  NotApplicable,
  BroadcastCandidate,
  PartitionedReadCandidate,
  FanoutMaybe,
  Unknown,
};

const char *stringifyFootprintStatus(PolyhedralFootprintStatus status);
const char *stringifyFootprintKind(PolyhedralFootprintKind kind);
const char *stringifyFootprintOverlapKind(PolyhedralFootprintOverlapKind kind);
const char *stringifyMemrefWawHazardStatus(PolyhedralMemrefWawHazardStatus status);
const char *stringifyMemrefFanoutFootprintKind(PolyhedralMemrefFanoutFootprintKind kind);

#if STREAMHLS_ENABLE_POLYHEDRAL
/// Owns one ISL set in the scop-local context. Move-only RAII.
class OwnedIslSet {
public:
  OwnedIslSet() = default;
  explicit OwnedIslSet(isl_set *set);
  OwnedIslSet(OwnedIslSet &&other) noexcept;
  OwnedIslSet &operator=(OwnedIslSet &&other) noexcept;
  OwnedIslSet(const OwnedIslSet &) = delete;
  OwnedIslSet &operator=(const OwnedIslSet &) = delete;
  ~OwnedIslSet();

  isl_set *get() const { return set; }
  bool isValid() const { return set != nullptr; }

private:
  isl_set *set = nullptr;
};
#else
class OwnedIslSet {
public:
  bool isValid() const { return false; }
};
#endif

struct PolyhedralAccessFootprint {
  unsigned footprintId = 0;
  unsigned accessInstanceId = 0;
  unsigned stmtId = 0;
  int memrefId = -1;
  PolyhedralFootprintKind kind = PolyhedralFootprintKind::Unknown;
  PolyhedralFootprintStatus status = PolyhedralFootprintStatus::Unavailable;
#if STREAMHLS_ENABLE_POLYHEDRAL
  OwnedIslSet footprintSet;
#endif
  std::string footprintText;
  std::string reason;
};

struct PolyhedralFootprintOverlap {
  unsigned overlapId = 0;
  int memrefId = -1;
  unsigned lhsFootprintId = 0;
  unsigned rhsFootprintId = 0;
  PolyhedralFootprintOverlapKind kind = PolyhedralFootprintOverlapKind::Unknown;
  std::string reason;
};

struct PolyhedralMemrefWawHazardRefinement {
  unsigned memrefId = 0;
  PolyhedralMemrefWawHazardStatus status =
      PolyhedralMemrefWawHazardStatus::NoMultiWriter;
  std::string reason;
};

struct PolyhedralMemrefFanoutFootprintRefinement {
  unsigned memrefId = 0;
  PolyhedralMemrefFanoutFootprintKind kind =
      PolyhedralMemrefFanoutFootprintKind::NotApplicable;
  std::string reason;
};

struct PolyhedralFootprintDiagnostics {
  unsigned footprintCount = 0;
  unsigned unavailableFootprintCount = 0;
  unsigned overlapPairCount = 0;
  unsigned disjointOverlapPairCount = 0;
  unsigned equalOverlapPairCount = 0;
  unsigned overlapsOverlapPairCount = 0;
  unsigned containsOverlapPairCount = 0;
  unsigned unknownOverlapPairCount = 0;
  unsigned writeFootprintPairCount = 0;
  unsigned writeFootprintDisjointPairCount = 0;
  unsigned writeFootprintOverlapPairCount = 0;
  unsigned writeFootprintUnknownPairCount = 0;
  unsigned wawHazardSuppressedByDisjointFootprintCount = 0;
  unsigned wawHazardKeptByOverlapFootprintCount = 0;
  unsigned equalReadFootprintBroadcastCount = 0;
  unsigned disjointReadFootprintPartitionCandidateCount = 0;
  unsigned overlapReadFootprintFanoutCount = 0;
  unsigned unknownReadFootprintFanoutCount = 0;
  llvm::SmallVector<PolyhedralMemrefWawHazardRefinement, 8> wawRefinements;
  llvm::SmallVector<PolyhedralMemrefFanoutFootprintRefinement, 8> fanoutRefinements;
};

void buildAccessFootprints(PolyhedralScop &scop, IslCtxOwner &ctxOwner);
void buildFootprintOverlaps(PolyhedralScop &scop);
void computeFootprintDiagnostics(PolyhedralScop &scop);

bool memrefHasFootprintRefinedWawHazard(const PolyhedralScop &scop,
                                        const PolyhedralDataflowGraph &pdfg,
                                        unsigned memrefId);

PolyhedralMemrefFanoutFootprintKind
lookupMemrefFanoutFootprintKind(const PolyhedralScop &scop, unsigned memrefId);

void applyFootprintFeatures(PolyhedralDataflowFeatures &features,
                            const PolyhedralScop &scop);

void applyFootprintDseFeatures(PolyhedralDseFeatures &dse,
                               const PolyhedralScop &scop);

} // namespace polyhedral
} // namespace streamhls
} // namespace mlir

#endif // STREAMHLS_ANALYSIS_POLYHEDRAL_ACCESS_FOOTPRINT_H
