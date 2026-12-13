// SPDX-License-Identifier: MPL-2.0
// Copyright © 2021 Skyline Team and Contributors (https://github.com/skyline-emu/)
// Copyright © 2022 Ryujinx Team and Contributors (https://github.com/Ryujinx/)

#include <soc.h>
#include <soc/gm20b/gmmu.h>
#include <soc/gm20b/channel.h>
#include "gpfifo.h"

namespace skyline::soc::gm20b::engine {
    static std::atomic<u32> syncpointTraceCount{};

    GPFIFO::GPFIFO(host1x::SyncpointSet &syncpoints, ChannelContext &channelCtx) : syncpoints(syncpoints), channelCtx(channelCtx) {}

    void GPFIFO::CallMethod(u32 method, u32 argument) {
        LOGD("Called method in GPFIFO: 0x{:X} args: 0x{:X}", method, argument);

        registers.raw[method] = argument;

        switch (method) {
            ENGINE_STRUCT_CASE(syncpoint, action, {
                if (action.operation == Registers::Syncpoint::Operation::Incr) {
                    const u32 traceIndex{syncpointTraceCount.fetch_add(1, std::memory_order_relaxed)};
                    const u32 guestBefore{syncpoints.at(action.index).guest.Load()};
                    LOGD("Increment syncpoint: {}", +action.index);
                    if (traceIndex < 100000)
                        LOGI("GPU trace: syncpoint increment queued #{} id={} guestBefore={} hostBefore={}",
                             traceIndex + 1, +action.index, guestBefore, syncpoints.at(action.index).host.Load());
                    channelCtx.executor.AddDeferredAction([=, syncpoints = &this->syncpoints, index = action.index]() {
                        const u32 hostBefore{syncpoints->at(index).host.Load()};
                        const u32 hostAfter{syncpoints->at(index).host.Increment()};
                        if (traceIndex < 100000)
                            LOGI("GPU trace: syncpoint host increment complete #{} id={} hostBefore={} hostAfter={} guest={}",
                                 traceIndex + 1, +index, hostBefore, hostAfter, syncpoints->at(index).guest.Load());
                    });
                    const u32 guestAfter{syncpoints.at(action.index).guest.Increment()};
                    if (traceIndex < 100000)
                        LOGI("GPU trace: syncpoint guest incremented #{} id={} guestAfter={}",
                             traceIndex + 1, +action.index, guestAfter);
                } else if (action.operation == Registers::Syncpoint::Operation::Wait) {
                    const u32 traceIndex{syncpointTraceCount.fetch_add(1, std::memory_order_relaxed)};
                    const u32 target{registers.syncpoint->payload};
                    if (traceIndex < 100000)
                        LOGI("GPU trace: syncpoint wait begin #{} id={} target={} guest={} host={}",
                             traceIndex + 1, +action.index, target,
                             syncpoints.at(action.index).guest.Load(), syncpoints.at(action.index).host.Load());

                    // Wait forever for another channel to increment

                    channelCtx.executor.Submit();
                    channelCtx.Unlock();
                    const bool waitCompleted{syncpoints.at(action.index).host.Wait(target, std::chrono::steady_clock::duration::max())};
                    channelCtx.Lock();
                    if (traceIndex < 100000)
                        LOGI("GPU trace: syncpoint wait end #{} id={} target={} completed={} guest={} host={}",
                             traceIndex + 1, +action.index, target, waitCompleted,
                             syncpoints.at(action.index).guest.Load(), syncpoints.at(action.index).host.Load());
                }
            })

            ENGINE_STRUCT_CASE(semaphore, action, {
                u64 address{registers.semaphore->address};

                switch (action.operation) {
                    case Registers::Semaphore::Operation::Acquire:
                        LOGD("Acquire semaphore: 0x{:X} payload: {}", address, registers.semaphore->payload);
                        channelCtx.executor.Submit();
                        channelCtx.Unlock();

                        while (channelCtx.asCtx->gmmu.Read<u32>(address) != registers.semaphore->payload)
                            std::this_thread::yield();

                        channelCtx.Lock();
                        break;
                    case Registers::Semaphore::Operation::Release:
                        channelCtx.executor.AddDeferredAction([this, action, address, payload = registers.semaphore->payload] () {
                            // Write timestamp first to ensure ordering
                            if (action.releaseSize == Registers::Semaphore::ReleaseSize::SixteenBytes) {
                                channelCtx.asCtx->gmmu.Write<u32>(address + 4, 0);
                                channelCtx.asCtx->gmmu.Write(address + 8, GetGpuTimeTicks());
                            }

                            channelCtx.asCtx->gmmu.Write(address, payload);
                        });

                        LOGD("SemaphoreRelease: address: 0x{:X} payload: {}", address, registers.semaphore->payload);
                        break;
                    case Registers::Semaphore::Operation::AcqGeq    :
                        LOGD("Acquire semaphore: 0x{:X} payload: {}", address, registers.semaphore->payload);
                        channelCtx.executor.Submit();
                        channelCtx.Unlock();

                        while (channelCtx.asCtx->gmmu.Read<u32>(address) < registers.semaphore->payload)
                            std::this_thread::yield();

                        channelCtx.Lock();
                        break;
                    case Registers::Semaphore::Operation::Reduction: {
                        u32 origVal{channelCtx.asCtx->gmmu.Read<u32>(address)};
                        bool isSigned{action.format == Registers::Semaphore::Format::Signed};

                        // https://github.com/NVIDIA/open-gpu-doc/blob/b7d1bd16fe62135ebaec306b39dfdbd9e5657827/manuals/turing/tu104/dev_pbdma.ref.txt#L3549
                        u32 val{[](Registers::Semaphore::Reduction reduction, u32 origVal, u32 payload, bool isSigned) {
                            switch (reduction) {
                                case Registers::Semaphore::Reduction::Min:
                                    if (isSigned)
                                        return static_cast<u32>(std::min(static_cast<i32>(origVal), static_cast<i32>(payload)));
                                    else
                                        return std::min(origVal, payload);
                                case Registers::Semaphore::Reduction::Max:
                                    if (isSigned)
                                        return static_cast<u32>(std::max(static_cast<i32>(origVal), static_cast<i32>(payload)));
                                    else
                                        return std::max(origVal, payload);
                                case Registers::Semaphore::Reduction::Xor:
                                    return origVal ^ payload;
                                case Registers::Semaphore::Reduction::And:
                                    return origVal & payload;
                                case Registers::Semaphore::Reduction::Or:
                                    return origVal | payload;
                                case Registers::Semaphore::Reduction::Add:
                                    if (isSigned)
                                        return static_cast<u32>(static_cast<i32>(origVal) + static_cast<i32>(payload));
                                    else
                                        return origVal + payload;
                                case Registers::Semaphore::Reduction::Inc:
                                    return (origVal >= payload) ? 0 : origVal + 1;
                                case Registers::Semaphore::Reduction::Dec:
                                    return (origVal == 0 || origVal > payload) ? payload : origVal - 1;
                            }
                        }(registers.semaphore->action.reduction, origVal, registers.semaphore->payload, isSigned)};
                        LOGD("SemaphoreReduction: address: 0x{:X} op: {} payload: {} original value: {} reduced value: {}",
                                      address, static_cast<u8>(registers.semaphore->action.reduction), registers.semaphore->payload, origVal, val);

                        channelCtx.asCtx->gmmu.Write(address, val);
                        break;
                    }
                    default:
                        LOGW("Unimplemented semaphore operation: 0x{:X}", static_cast<u8>(registers.semaphore->action.operation));
                        break;
                }
            })
            ENGINE_CASE(wfi, {
                channelCtx.executor.AddFullBarrier();
            })
            ENGINE_CASE(setReference, {
                channelCtx.executor.AddFullBarrier();
            })
        }
    };
}
