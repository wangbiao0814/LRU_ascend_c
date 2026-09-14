// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <limits>

#include "torch_kernel_helper.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

#include "aclrtlaunch_sort_lru_frequency.h"

namespace ascend_kernel {
namespace {

constexpr int64_t kUbAlignment = 32;
constexpr int64_t kSortAlignment = 32;
constexpr int64_t kUbReserveBytes = 8 * 1024;
constexpr int64_t kBytesWithoutSortTmpPerElement = 36;
constexpr int64_t kNominalSortTmpBytesPerElement = 12;
constexpr int64_t kMaxSortLength = 65536;
constexpr int64_t kMaxSortRepeats = 255;
constexpr int64_t kMaxMergeElements = 4095;

int64_t AlignUp(int64_t value, int64_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

int64_t AlignDown(int64_t value, int64_t alignment)
{
    return value / alignment * alignment;
}

struct UbPlan {
    int64_t chunkSize;
    int64_t numChunks;
    int64_t sortTmpBytes;
};

UbPlan MakeUbPlan(
    int64_t sortLength, int64_t ubSizeBytes,
    const platform_ascendc::PlatformAscendC &platform)
{
    TORCH_CHECK(ubSizeBytes > kUbReserveBytes,
                "sort_lru_frequency: UB is smaller than the safety reserve");
    const int64_t usableUb = ubSizeBytes - kUbReserveBytes;

    // The nominal design uses 48 bytes per logical element. Re-query the
    // target CANN Sort temporary requirement for every candidate so a version
    // with a larger temporary allocation cannot overrun UB.
    int64_t candidate = AlignDown(
        usableUb / (kBytesWithoutSortTmpPerElement +
                    kNominalSortTmpBytesPerElement),
        kSortAlignment);
    candidate = std::min(candidate, kMaxSortRepeats * kSortAlignment);
    candidate = std::min(candidate,
                         AlignDown(kMaxMergeElements, kSortAlignment));

    int64_t selected = 0;
    int64_t selectedTmpBytes = 0;
    while (candidate >= kSortAlignment) {
        const int64_t queriedTmpBytes = AlignUp(
            static_cast<int64_t>(AscendC::GetSortTmpSize(
                platform, static_cast<uint32_t>(candidate), sizeof(float))),
            kUbAlignment);
        const int64_t tmpBytes = std::max(
            queriedTmpBytes, candidate * kNominalSortTmpBytesPerElement);
        const int64_t totalBytes =
            candidate * kBytesWithoutSortTmpPerElement + tmpBytes;
        if (totalBytes <= usableUb) {
            selected = candidate;
            selectedTmpBytes = tmpBytes;
            break;
        }
        candidate -= kSortAlignment;
    }
    TORCH_CHECK(selected >= kSortAlignment,
                "sort_lru_frequency: insufficient UB for one Sort repeat");

    if (sortLength <= selected) {
        selected = AlignUp(sortLength, kSortAlignment);
        const int64_t queriedTmpBytes = AlignUp(
            static_cast<int64_t>(AscendC::GetSortTmpSize(
                platform, static_cast<uint32_t>(selected), sizeof(float))),
            kUbAlignment);
        selectedTmpBytes = std::max(
            queriedTmpBytes, selected * kNominalSortTmpBytesPerElement);
        TORCH_CHECK(
            selected * kBytesWithoutSortTmpPerElement + selectedTmpBytes <=
                usableUb,
            "sort_lru_frequency: aligned row does not fit in UB");
    }

    const int64_t numChunks = (sortLength + selected - 1) / selected;
    return {selected, numChunks, selectedTmpBytes};
}

}  // namespace

at::Tensor sort_lru_frequency(const at::Tensor &lruFrequency)
{
    TORCH_CHECK(lruFrequency.device().type() == at::DeviceType::PrivateUse1,
                "sort_lru_frequency: input must be on an NPU device");
    TORCH_CHECK(lruFrequency.scalar_type() == at::kInt,
                "sort_lru_frequency: input must have dtype int32");
    TORCH_CHECK(lruFrequency.dim() == 2,
                "sort_lru_frequency: input must be rank 2 [bs, 2k]");
    TORCH_CHECK(lruFrequency.size(0) > 0,
                "sort_lru_frequency: batch size must be positive");
    TORCH_CHECK(lruFrequency.size(1) > 0 &&
                    lruFrequency.size(1) % 2 == 0,
                "sort_lru_frequency: the last dimension must be positive and even");

    const int64_t batchSize = lruFrequency.size(0);
    const int64_t sortLength = lruFrequency.size(1);
    TORCH_CHECK(sortLength <= kMaxSortLength,
                "sort_lru_frequency: 2k must be <= ", kMaxSortLength,
                " so the low 16-bit id can represent [0, 2k-1]");

    auto ascendcPlatform =
        platform_ascendc::PlatformAscendCManager::GetInstance();
    const int64_t coreNum =
        static_cast<int64_t>(ascendcPlatform->GetCoreNumAiv());
    uint64_t ubSizeRaw = 0;
    ascendcPlatform->GetCoreMemSize(platform_ascendc::CoreMemType::UB,
                                    ubSizeRaw);
    const int64_t ubSizeBytes = static_cast<int64_t>(ubSizeRaw);
    TORCH_CHECK(coreNum > 0,
                "sort_lru_frequency: platform reports no AIV cores");
    TORCH_CHECK(batchSize <= coreNum,
                "sort_lru_frequency: one-row-per-AIV requires bs <= ",
                coreNum, ", got ", batchSize);

    const UbPlan plan =
        MakeUbPlan(sortLength, ubSizeBytes, *ascendcPlatform);
    TORCH_CHECK(plan.chunkSize / kSortAlignment <= kMaxSortRepeats,
                "sort_lru_frequency: Sort repeat count exceeds 255");

    at::Tensor inputContiguous = lruFrequency.contiguous();
    at::Tensor output = at::empty_like(inputContiguous);

    int64_t workspaceElements = 1;
    if (plan.numChunks > 1) {
        TORCH_CHECK(
            batchSize <= std::numeric_limits<int64_t>::max() /
                             (4 * sortLength),
            "sort_lru_frequency: workspace size overflow");
        workspaceElements = batchSize * sortLength * 4;
    }
    at::Tensor workspace = at::empty(
        {workspaceElements},
        inputContiguous.options().dtype(at::kFloat));

    uint32_t blockDim = static_cast<uint32_t>(batchSize);
    int64_t chunkSize = plan.chunkSize;
    int64_t numChunks = plan.numChunks;
    int64_t sortTmpBytes = plan.sortTmpBytes;
    EXEC_KERNEL_CMD(sort_lru_frequency, blockDim, inputContiguous, output,
                    workspace, batchSize, sortLength, chunkSize, numChunks,
                    sortTmpBytes);
    return output;
}

}  // namespace ascend_kernel
