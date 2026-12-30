/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *    http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file l1_matmul_cache.h
 * \brief
 */

#ifndef L1_MATMUL_CACHE_H
#define L1_MATMUL_CACHE_H

namespace L1MatmulCache {

using namespace AscendC;

template <typename T>
class L1MemCache {
public:
    __aicore__ inline L1MemCache() {}

    __aicore__ inline void Init(const LocalTensor<T> &cachingMem, const uint32_t elementsNum, const uint32_t mBlockSize,
        const uint32_t kBlockSize) {
        memCache = cachingMem;
        fullElementsSize = elementsNum;
        maxMBlockSize = mBlockSize;
        maxKBlockSize = kBlockSize;
        memberBlockSize = mBlockSize * kBlockSize;
        maxMemberBlocksNum = fullElementsSize / memberBlockSize;
        Update(0, 0, 0);
    }

    __aicore__ inline void GetTensor(LocalTensor<T> &dstTensor, bool &emptyMem, const uint64_t mBegin,
        const uint32_t mSize, const uint32_t kBegin, const uint32_t kSize, const uint32_t fullKSize);

    __aicore__ inline uint32_t GetMemberBlocks();

    __aicore__ inline void FreeBuff();

private:
    __aicore__ inline void Update(const uint32_t mBegin, const uint32_t mSize, const uint32_t fullKSize);

    __aicore__ inline void AllocBlocks();

private:
    static constexpr uint16_t M0_FACTOR32 = 16;
    static constexpr uint16_t K0_FACTOR32 = 32 / sizeof(T);
    LocalTensor<T> memCache;
    uint32_t fullElementsSize, mSigBegin, mSigBlockSize, kSigSize, maxMemberBlocksNum, currentMemberBlocksNum,
        beginIDMemberOriBlock, memberBlockSize, maxBlocksNum, beginIDInMemoryBlock, maxMBlockSize, maxKBlockSize;
};
template <typename T>
__aicore__ inline void L1MemCache<T>::Update(const uint32_t mBegin, const uint32_t mSize, const uint32_t fullKSize) {
    mSigBegin = mBegin;
    mSigBlockSize = mSize;
    kSigSize = fullKSize;
    AllocBlocks();
    maxBlocksNum = (kSigSize + maxKBlockSize - 1) / maxKBlockSize;
}
template <typename T>
__aicore__ inline void L1MemCache<T>::AllocBlocks() {
    beginIDMemberOriBlock = 0;
    beginIDInMemoryBlock = 0;
    currentMemberBlocksNum = 0;
}

template <typename T>
__aicore__ inline void L1MemCache<T>::GetTensor(LocalTensor<T> &dstTensor, bool &emptyMem, const uint64_t mBegin,
    const uint32_t mSize, const uint32_t kBegin, const uint32_t kSize, const uint32_t fullKSize) {
    const bool isOldSession = (mBegin == mSigBegin) && (mSize == mSigBlockSize) && (kSigSize == fullKSize);
    if (!isOldSession) {
        Update(mBegin, mSize, fullKSize);
    }

    const uint32_t expectedIdBlockBegin = kBegin / maxKBlockSize;
    const uint32_t kSizeAligned = ((kSize + maxKBlockSize - 1) / maxKBlockSize) * maxKBlockSize;

    uint32_t shiftedExpectIdBlockBegin = (maxBlocksNum + expectedIdBlockBegin - beginIDMemberOriBlock) % maxBlocksNum;
    const uint32_t numBlocks = kSizeAligned / maxKBlockSize;
    uint32_t memPtr = 0;
    if ((numBlocks > 0) && (currentMemberBlocksNum >= (shiftedExpectIdBlockBegin + numBlocks))) {
        memPtr = ((beginIDInMemoryBlock + shiftedExpectIdBlockBegin) % maxMemberBlocksNum) * memberBlockSize;
        dstTensor = memCache[memPtr];

        emptyMem = false;
    } else {
        if (shiftedExpectIdBlockBegin == currentMemberBlocksNum) {
            if ((currentMemberBlocksNum + numBlocks) >= maxMemberBlocksNum) {
                uint32_t diffBlocks = currentMemberBlocksNum + numBlocks - maxMemberBlocksNum;
                beginIDMemberOriBlock = (beginIDMemberOriBlock + diffBlocks) % maxBlocksNum;
                memPtr = ((beginIDInMemoryBlock + shiftedExpectIdBlockBegin) % maxMemberBlocksNum) * memberBlockSize;
                beginIDInMemoryBlock = (beginIDInMemoryBlock + diffBlocks) % maxMemberBlocksNum;
                currentMemberBlocksNum = maxMemberBlocksNum;
            } else {
                currentMemberBlocksNum = (currentMemberBlocksNum + numBlocks) % maxMemberBlocksNum;
                memPtr = ((beginIDInMemoryBlock + shiftedExpectIdBlockBegin) % maxMemberBlocksNum) * memberBlockSize;
            }
            emptyMem = true;

            dstTensor = memCache[memPtr];
        } else {
            emptyMem = false;
        }
    }
}

template <typename T>
__aicore__ inline uint32_t L1MemCache<T>::GetMemberBlocks() {
    return currentMemberBlocksNum;
}

template <typename T>
__aicore__ inline void L1MemCache<T>::FreeBuff() {
    Update(0, 0, 0);
}
} // namespace L1MatmulCache
#endif // L1_MATMUL_CACHE_H
