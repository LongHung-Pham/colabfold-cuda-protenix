// A job's pocket and contact constraints on the device: each site's per-pair term as a table of a few rows and each
// pair's row in it (cpp/featurise/constraints.h, built on the host from the site's own weights and the batch the
// featuriser exported), ADDED to a pair - so no existing kernel changes and a fold without constraints is the one it
// was. boltz2's two sites already add the unspecified constant to every pair; their table is the term MINUS it.
//   boltz2: trunk.embedder.contact* (the z-init) and confidence.reembed.contact* (the head's rebuilt z)
//   chai-1: trunk.embedder.chaiRestraintTrunk (the z-init) and diffusion.conditioning.structurePairWeights rows
//           149..162 (its structure pair, beside the trunk's)
//   protenix05_constraint: trunk.embedder.protenix{Pocket,Contact,ContactAtom,SubstructureZero} (z-init only)
#pragma once
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "../../cpp/featurise/constraints.h"

struct ConstraintTable { const float* index = nullptr; const float* table = nullptr; int entries = 0; };

// pair[p][c] += table[index[p]][c] over pairs [first, end), the pair stored float or bf16 (PT)
template <class PT = float>
__global__ void addConstraintTableK(float* pair, const float* __restrict__ index, const float* __restrict__ table,
                                    size_t first, size_t end, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x, p = first + t / C;
  if (p >= end) return;
  int c = (int)(t % C);
  size_t at = p * C + c;
  pairSt<PT>(pair, at, pairLd<PT>(pair, at) + __ldg(table + (size_t)__ldg(index + p) * C + c));
}
template <class PT = float>
inline void addConstraintTable(float* pair, const ConstraintTable& t, size_t first, size_t end, int C) {
  if (t.table == nullptr || end <= first) return;
  addConstraintTableK<PT><<<blocks((end - first) * C), 256, 0, STREAM>>>(pair, t.index, t.table, first, end, C);
}
// pair[p][c] += bias[c] over pairs [first, end) (protenix05_constraint's substructure_z_embedder(0) constant when unconstrained)
template <class PT = float>
__global__ void addPairBiasK(float* pair, const float* __restrict__ bias, size_t first, size_t end, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if ((C & 3) == 0) {
    size_t c4 = (size_t)(C >> 2), p = first + t / c4;
    if (p >= end) return;
    int c = (int)(t % c4) << 2;
    size_t at = p * C + c;
    float4 pv = pairLd4<PT>(pair, at);
    float4 b = __ldg(reinterpret_cast<const float4*>(bias + c));
    pairSt4<PT>(pair, at, make_float4(pv.x + b.x, pv.y + b.y, pv.z + b.z, pv.w + b.w));
    return;
  }
  size_t p = first + t / C;
  if (p >= end) return;
  int c = (int)(t % C);
  size_t at = p * C + c;
  pairSt<PT>(pair, at, pairLd<PT>(pair, at) + __ldg(bias + c));
}
template <class PT = float>
inline void addPairBias(float* pair, const float* bias, size_t first, size_t end, int C) {
  if (bias == nullptr || end <= first) return;
  size_t elems = (C & 3) == 0 ? (end - first) * (size_t)(C >> 2) : (end - first) * (size_t)C;
  addPairBiasK<PT><<<blocks(elems), 256, 0, STREAM>>>(pair, bias, first, end, C);
}
// ...into rows of a wider buffer: out[row][offset + c] += table[index[p0 + row]][c] (chai-1's structure pair rows)
__global__ void addConstraintRowsK(float* out, const float* __restrict__ index, const float* __restrict__ table,
                                   size_t p0, size_t rows, int stride, int offset, int C) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= rows * C) return;
  size_t row = t / C; int c = (int)(t % C);
  out[row * stride + offset + c] += __ldg(table + (size_t)__ldg(index + p0 + row) * C + c);
}

// the table for one site, rebuilt for each job (known by its segment: the next job's file is mapped at the same address)
inline ConstraintTable constraintTableFor(const std::string& site, const std::string& batchKey,
                                          const std::function<lf::ContactTable()>& build) {
  static LF_TLS std::map<std::string, std::pair<int, std::pair<ConstraintTable, std::vector<float*>>>> cache;
  if (!M.has(batchKey)) return {};
  const int seg = M.at(batchKey).seg;
  auto it = cache.find(site);
  if (it != cache.end() && it->second.first == seg) return it->second.second.first;
  if (it != cache.end()) for (float* d : it->second.second.second) CK(cudaFree(d));
  lf::ContactTable t = build();
  float* index = upload(t.index.data(), t.index.size());
  float* table = upload(t.table.data(), t.table.size());
  ConstraintTable out{index, table, t.entries};
  cache[site] = {seg, {out, {index, table}}};
  return out;
}
inline std::vector<float> hostCopy(const std::string& k) { const float* p = M.f(k); return std::vector<float>(p, p + M.len(k)); }

// boltz2's contact conditioning at the site whose weights are `pre` + contact* (trunk.embedder., confidence.reembed.):
// each row the whole term minus the unspecified constant every pair already carries. Its weights are read either way,
// so an unconstrained fold does not list them as never read.
inline ConstraintTable boltz2ConstraintTable(const std::string& pre, int C) {
  const float *fw = M.f(pre + "contactFourierWeights"), *fb = M.f(pre + "contactFourierBias");
  const float *ew = M.f(pre + "contactEncoderWeights"), *eb = M.f(pre + "contactEncoderBias");
  const float *un = M.f(pre + "contactEncodingUnspecified"), *us = M.f(pre + "contactEncodingUnselected");
  return constraintTableFor(pre, "batch.contactConditioning", [&] {
    lf::ContactTable t = lf::boltz2ContactTable(hostCopy("batch.contactConditioning"), hostCopy("batch.contactThreshold"),
                                                fw, fb, ew, eb, un, us, C);
    for (int r = 0; r < t.entries; ++r) for (int c = 0; c < C; ++c) t.table[(size_t)r * C + c] -= un[c];
    return t;
  });
}
// chai-1's two restraints through `rows` (14, C), the weight `key` from its row `first`
inline ConstraintTable chai1ConstraintTable(const std::string& site, const std::string& key, int first, int C) {
  if (M.has("batch.tokenDistanceRestraint") && !hasW(key)) {
    fprintf(stderr, "the job has pocket or contact constraints and these chai-1 weights carry no %s: delete the cached"
                    " blob to fetch the current one\n", key.c_str());
    lfExit(1);
  }
  return constraintTableFor(site, "batch.tokenDistanceRestraint", [&] {
    const float* w = M.f(key) + (size_t)first * C;
    return lf::chai1RestraintTable(hostCopy("batch.tokenDistanceRestraint"), hostCopy("batch.tokenPairPocketRestraint"), w, C);
  });
}
// protenix_base_constraint_v0.5.0: z_constraint added into z_init (pocket, contact, contact_atom + substructure(0) bias).
// Returns an empty table when the job carries no constraints (caller then adds protenixSubstructureZero directly).
inline void checkProtenixWeight(const std::string& pre, const std::string& suffix, size_t expected, const char* what) {
  const std::string key = pre + suffix;
  if (!hasW(key) || lenW(key) != expected) {
    fprintf(stderr, "the input carries %s and %s is %s (expected %zu)\n",
            what, key.c_str(), hasW(key) ? ("length " + std::to_string(lenW(key))).c_str() : "missing", expected);
    lfExit(1);
  }
}
inline void checkProtenixConstraintWeights(const std::string& pre, int C) {
  if (M.has("batch.protenixPocket"))
    checkProtenixWeight(pre, "protenixPocket", (size_t)C, "Protenix pocket constraints");
  if (M.has("batch.protenixContactMax"))
    checkProtenixWeight(pre, "protenixContact", (size_t)2 * C, "Protenix contact constraints");
  if (M.has("batch.protenixContactAtomMax"))
    checkProtenixWeight(pre, "protenixContactAtom", (size_t)2 * C, "Protenix atom contact constraints");
}
inline ConstraintTable protenixConstraintTable(const std::string& pre, size_t totalPairs, int C) {
  const std::string key = M.has("batch.protenixPocket") ? "batch.protenixPocket"
                        : M.has("batch.protenixContactMax") ? "batch.protenixContactMax"
                        : M.has("batch.protenixContactAtomMax") ? "batch.protenixContactAtomMax" : "";
  if (key.empty()) return {};
  checkProtenixConstraintWeights(pre, C);
  checkProtenixWeight(pre, "protenixSubstructureZero", (size_t)C, "Protenix constraints");
  const float* pw = M.has("batch.protenixPocket") ? M.f(pre + "protenixPocket") : nullptr;
  const float* cw = M.has("batch.protenixContactMax") ? M.f(pre + "protenixContact") : nullptr;
  const float* aw = M.has("batch.protenixContactAtomMax") ? M.f(pre + "protenixContactAtom") : nullptr;
  const float* sz = M.f(pre + "protenixSubstructureZero");
  return constraintTableFor("protenix.trunk", key, [&] {
    auto maybe = [](const std::string& k) { return M.has(k) ? hostCopy(k) : std::vector<float>{}; };
    return lf::protenixConstraintTable(totalPairs, maybe("batch.protenixPocket"), maybe("batch.protenixContactMin"),
                                       maybe("batch.protenixContactMax"), maybe("batch.protenixContactAtomMin"),
                                       maybe("batch.protenixContactAtomMax"), pw, cw, aw, sz, C);
  });
}
