// Licensed under the BSD 3-Clause License (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause

#include "kernel_operator.h"

namespace {

using AscendC::GlobalTensor;
using AscendC::LocalTensor;

__aicore__ inline int64_t MinI64(int64_t lhs, int64_t rhs)
{
    return lhs < rhs ? lhs : rhs;
}

__aicore__ inline int64_t AlignUp32(int64_t value)
{
    return (value + 31) / 32 * 32;
}

__aicore__ inline void WaitMte2Done()
{
    event_t eventId = static_cast<event_t>(
        AscendC::GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE2_S));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(eventId);
}

__aicore__ inline void WaitMte3Done()
{
    event_t eventId = static_cast<event_t>(
        AscendC::GetTPipePtr()->FetchEventID(AscendC::HardEvent::MTE3_S));
    AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(eventId);
}

__aicore__ inline void WaitVDone()
{
    event_t eventId = static_cast<event_t>(
        AscendC::GetTPipePtr()->FetchEventID(AscendC::HardEvent::V_S));
    AscendC::SetFlag<AscendC::HardEvent::V_S>(eventId);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(eventId);
}

class KernelSortLruFrequency {
public:
    __aicore__ inline KernelSortLruFrequency() {}

    __aicore__ inline void Init(
        GM_ADDR input, GM_ADDR output, GM_ADDR workspace, int64_t batchSize,
        int64_t sortLength, int64_t chunkSize, int64_t numChunks,
        int64_t sortTmpBytes)
    {
        batchSize_ = batchSize;
        sortLength_ = sortLength;
        chunkSize_ = chunkSize;
        numChunks_ = numChunks;
        blockIdx_ = static_cast<int64_t>(AscendC::GetBlockIdx());
        rowBase_ = blockIdx_ * sortLength_;

        inputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t *>(input),
            batchSize_ * sortLength_);
        outputGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint32_t *>(output),
            batchSize_ * sortLength_);

        if (numChunks_ > 1) {
            const int64_t perRowWords = sortLength_ * 4;
            __gm__ float *workspaceBase =
                reinterpret_cast<__gm__ float *>(workspace);
            wsA_.SetGlobalBuffer(workspaceBase + blockIdx_ * perRowWords,
                                 sortLength_ * 2);
            wsB_.SetGlobalBuffer(
                workspaceBase + blockIdx_ * perRowWords + sortLength_ * 2,
                sortLength_ * 2);
        }

        pipe_.InitBuffer(inBuf1_,
                         static_cast<uint32_t>(chunkSize_ * 2 * sizeof(float)));
        pipe_.InitBuffer(inBuf2_,
                         static_cast<uint32_t>(chunkSize_ * 2 * sizeof(float)));
        pipe_.InitBuffer(outBuf1_,
                         static_cast<uint32_t>(chunkSize_ * 4 * sizeof(float)));
        pipe_.InitBuffer(outBuf2_,
                         static_cast<uint32_t>(chunkSize_ * sizeof(uint32_t)));
        pipe_.InitBuffer(tmpBuf_, static_cast<uint32_t>(sortTmpBytes));
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= batchSize_) {
            return;
        }
        if (numChunks_ == 1) {
            SortChunkToOutput();
            return;
        }

        SortChunksToWorkspaceA();
        int32_t finalIsA = TreeMerge();
        ExtractWorkspaceToOutput(finalIsA);
    }

private:
    __aicore__ inline void CopyPackedIn(
        LocalTensor<uint32_t> dst, int64_t gmOffset, int64_t count)
    {
        AscendC::DataCopyExtParams params{};
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(count * sizeof(uint32_t));
        params.srcStride = 0;
        params.dstStride = 0;
        const int64_t remainder = count % 8;
        AscendC::DataCopyPadExtParams<uint32_t> pad{};
        pad.isPad = remainder != 0;
        pad.leftPadding = 0;
        pad.rightPadding = static_cast<uint8_t>(remainder == 0 ? 0 : 8 - remainder);
        pad.paddingValue = static_cast<uint32_t>(0);
        AscendC::DataCopyPad(dst, inputGm_[gmOffset], params, pad);
        WaitMte2Done();
    }

    __aicore__ inline void CopyRecordsIn(
        LocalTensor<float> dst, GlobalTensor<float> &src, int64_t wordOffset,
        int64_t recordCount)
    {
        const int64_t wordCount = recordCount * 2;
        AscendC::DataCopyExtParams params{};
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(wordCount * sizeof(float));
        params.srcStride = 0;
        params.dstStride = 0;
        const int64_t remainder = wordCount % 8;
        AscendC::DataCopyPadExtParams<float> pad{};
        pad.isPad = remainder != 0;
        pad.leftPadding = 0;
        pad.rightPadding = static_cast<uint8_t>(remainder == 0 ? 0 : 8 - remainder);
        pad.paddingValue = 0.0f;
        AscendC::DataCopyPad(dst, src[wordOffset], params, pad);
        WaitMte2Done();
    }

    __aicore__ inline void CopyRecordsOut(
        GlobalTensor<float> &dst, int64_t wordOffset, LocalTensor<float> src,
        int64_t recordCount)
    {
        AscendC::DataCopyExtParams params{};
        params.blockCount = 1;
        params.blockLen =
            static_cast<uint32_t>(recordCount * 2 * sizeof(float));
        params.srcStride = 0;
        params.dstStride = 0;
        AscendC::DataCopyPad(dst[wordOffset], src, params);
        WaitMte3Done();
    }

    __aicore__ inline void CopyPayloadOut(
        LocalTensor<uint32_t> src, int64_t gmOffset, int64_t count)
    {
        AscendC::DataCopyExtParams params{};
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(count * sizeof(uint32_t));
        params.srcStride = 0;
        params.dstStride = 0;
        AscendC::DataCopyPad(outputGm_[gmOffset], src, params);
        WaitMte3Done();
    }

    __aicore__ inline LocalTensor<float> SortChunk(
        int64_t inputOffset, int64_t actualLen)
    {
        const int64_t alignedLen = AlignUp32(actualLen);
        LocalTensor<float> keyFp32 = inBuf1_.Get<float>();
        LocalTensor<uint32_t> packed = outBuf2_.Get<uint32_t>();
        LocalTensor<uint32_t> keyU32 = tmpBuf_.Get<uint32_t>();
        LocalTensor<float> sortTmp = tmpBuf_.Get<float>();
        LocalTensor<float> records = outBuf1_.Get<float>();

        AscendC::Duplicate(keyFp32, -__builtin_inff(),
                           static_cast<uint32_t>(alignedLen));
        AscendC::Duplicate(packed, static_cast<uint32_t>(0),
                           static_cast<uint32_t>(alignedLen));
        WaitVDone();
        CopyPackedIn(packed, inputOffset, actualLen);

        // Only overwrite valid keys. keyFp32[actualLen:alignedLen] must remain
        // -inf so padding sorts after a legitimate frequency of zero.
        AscendC::ShiftRight(keyU32, packed, static_cast<uint32_t>(16),
                            static_cast<int32_t>(actualLen));
        WaitVDone();
        AscendC::Cast(keyFp32, keyU32.ReinterpretCast<int32_t>(),
                      AscendC::RoundMode::CAST_NONE,
                      static_cast<uint32_t>(actualLen));
        WaitVDone();

        AscendC::Sort<float, true>(
            records, keyFp32, packed, sortTmp,
            static_cast<int32_t>(alignedLen / 32));
        WaitVDone();
        return records;
    }

    __aicore__ inline void SortChunkToOutput()
    {
        LocalTensor<float> records = SortChunk(rowBase_, sortLength_);
        LocalTensor<float> discardedKeys = inBuf2_.Get<float>();
        LocalTensor<uint32_t> payload = outBuf2_.Get<uint32_t>();
        const int64_t alignedLen = AlignUp32(sortLength_);
        AscendC::Extract(discardedKeys, payload, records,
                         static_cast<int32_t>(alignedLen / 32));
        WaitVDone();
        CopyPayloadOut(payload, rowBase_, sortLength_);
    }

    __aicore__ inline void SortChunksToWorkspaceA()
    {
        for (int64_t offset = 0; offset < sortLength_; offset += chunkSize_) {
            const int64_t actualLen = MinI64(chunkSize_, sortLength_ - offset);
            LocalTensor<float> records = SortChunk(rowBase_ + offset, actualLen);
            CopyRecordsOut(wsA_, offset * 2, records, actualLen);
        }
    }

    __aicore__ inline void CopyRecordRange(
        GlobalTensor<float> &src, GlobalTensor<float> &dst,
        int64_t srcRecordOffset, int64_t dstRecordOffset,
        int64_t recordCount)
    {
        LocalTensor<float> staging = inBuf1_.Get<float>();
        int64_t copied = 0;
        while (copied < recordCount) {
            const int64_t current =
                MinI64(chunkSize_, recordCount - copied);
            CopyRecordsIn(staging, src,
                          (srcRecordOffset + copied) * 2, current);
            CopyRecordsOut(dst, (dstRecordOffset + copied) * 2,
                           staging, current);
            copied += current;
        }
    }

    __aicore__ inline void MergeSegmentPair(
        GlobalTensor<float> &src, GlobalTensor<float> &dst,
        int64_t leftStart, int64_t leftLength,
        int64_t rightStart, int64_t rightLength)
    {
        LocalTensor<float> leftUb = inBuf1_.Get<float>();
        LocalTensor<float> rightUb = inBuf2_.Get<float>();
        LocalTensor<float> mergeUb = outBuf1_.Get<float>();
        LocalTensor<float> dummy = tmpBuf_.Get<float>();

        int64_t leftProgress = 0;
        int64_t rightProgress = 0;
        int64_t outputProgress = 0;
        while (leftProgress < leftLength && rightProgress < rightLength) {
            const int64_t leftCount =
                MinI64(chunkSize_, leftLength - leftProgress);
            const int64_t rightCount =
                MinI64(chunkSize_, rightLength - rightProgress);
            CopyRecordsIn(leftUb, src,
                          (leftStart + leftProgress) * 2, leftCount);
            CopyRecordsIn(rightUb, src,
                          (rightStart + rightProgress) * 2, rightCount);

            AscendC::MrgSortSrcList sortList(leftUb, rightUb, dummy, dummy);
            const uint16_t elementCountList[4] = {
                static_cast<uint16_t>(leftCount),
                static_cast<uint16_t>(rightCount), 0, 0};
            uint32_t sortedNum[4] = {0, 0, 0, 0};
            AscendC::MrgSort<float, true>(mergeUb, sortList,
                                          elementCountList, sortedNum,
                                          0b0011, 1);
            WaitVDone();

            const int64_t consumedLeft = static_cast<int64_t>(sortedNum[0]);
            const int64_t consumedRight = static_cast<int64_t>(sortedNum[1]);
            const int64_t outputCount = consumedLeft + consumedRight;
            CopyRecordsOut(dst, (leftStart + outputProgress) * 2,
                           mergeUb, outputCount);
            leftProgress += consumedLeft;
            rightProgress += consumedRight;
            outputProgress += outputCount;
        }

        if (leftProgress < leftLength) {
            CopyRecordRange(src, dst,
                            leftStart + leftProgress,
                            leftStart + outputProgress,
                            leftLength - leftProgress);
        } else if (rightProgress < rightLength) {
            int64_t remaining = rightLength - rightProgress;
            int64_t copied = 0;
            LocalTensor<float> staging = inBuf1_.Get<float>();
            while (copied < remaining) {
                const int64_t current = MinI64(chunkSize_, remaining - copied);
                CopyRecordsIn(staging, src,
                              (rightStart + rightProgress + copied) * 2,
                              current);
                CopyRecordsOut(dst,
                               (leftStart + outputProgress + copied) * 2,
                               staging, current);
                copied += current;
            }
        }
    }

    __aicore__ inline void MergeRound(
        GlobalTensor<float> &src, GlobalTensor<float> &dst, int64_t width)
    {
        const int64_t pairWidth = width * 2;
        for (int64_t start = 0; start < sortLength_; start += pairWidth) {
            const int64_t leftLength = MinI64(width, sortLength_ - start);
            const int64_t rightStart = start + leftLength;
            const int64_t rightLength = rightStart < sortLength_
                ? MinI64(width, sortLength_ - rightStart)
                : 0;
            if (rightLength == 0) {
                CopyRecordRange(src, dst, start, start, leftLength);
            } else {
                MergeSegmentPair(src, dst, start, leftLength,
                                 rightStart, rightLength);
            }
        }
    }

    __aicore__ inline int32_t TreeMerge()
    {
        int32_t sourceIsA = 1;
        for (int64_t width = chunkSize_; width < sortLength_; width *= 2) {
            if (sourceIsA != 0) {
                MergeRound(wsA_, wsB_, width);
            } else {
                MergeRound(wsB_, wsA_, width);
            }
            sourceIsA = 1 - sourceIsA;
        }
        return sourceIsA;
    }

    __aicore__ inline void ExtractWorkspaceChunk(
        GlobalTensor<float> &src, int64_t offset, int64_t actualLen)
    {
        const int64_t alignedLen = AlignUp32(actualLen);
        LocalTensor<float> records = inBuf1_.Get<float>();
        LocalTensor<float> discardedKeys = outBuf1_.Get<float>();
        LocalTensor<uint32_t> payload = outBuf2_.Get<uint32_t>();

        AscendC::Duplicate(records, 0.0f,
                           static_cast<uint32_t>(alignedLen * 2));
        WaitVDone();
        CopyRecordsIn(records, src, offset * 2, actualLen);
        AscendC::Extract(discardedKeys, payload, records,
                         static_cast<int32_t>(alignedLen / 32));
        WaitVDone();
        CopyPayloadOut(payload, rowBase_ + offset, actualLen);
    }

    __aicore__ inline void ExtractWorkspaceToOutput(int32_t finalIsA)
    {
        for (int64_t offset = 0; offset < sortLength_; offset += chunkSize_) {
            const int64_t actualLen = MinI64(chunkSize_, sortLength_ - offset);
            if (finalIsA != 0) {
                ExtractWorkspaceChunk(wsA_, offset, actualLen);
            } else {
                ExtractWorkspaceChunk(wsB_, offset, actualLen);
            }
        }
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inBuf1_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> inBuf2_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf1_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> outBuf2_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf_;
    GlobalTensor<uint32_t> inputGm_;
    GlobalTensor<uint32_t> outputGm_;
    GlobalTensor<float> wsA_;
    GlobalTensor<float> wsB_;
    int64_t batchSize_ = 0;
    int64_t sortLength_ = 0;
    int64_t chunkSize_ = 0;
    int64_t numChunks_ = 0;
    int64_t blockIdx_ = 0;
    int64_t rowBase_ = 0;
};

}  // namespace

extern "C" __global__ __aicore__ void sort_lru_frequency(
    GM_ADDR input, GM_ADDR output, GM_ADDR workspace, int64_t batchSize,
    int64_t sortLength, int64_t chunkSize, int64_t numChunks,
    int64_t sortTmpBytes)
{
    AscendC::SetAtomicNone();
    KernelSortLruFrequency op;
    op.Init(input, output, workspace, batchSize, sortLength, chunkSize,
            numChunks, sortTmpBytes);
    op.Process();
}
