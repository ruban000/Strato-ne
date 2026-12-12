// SPDX-License-Identifier: MPL-2.0
// Copyright © 2022 yuzu Emulator Project (https://yuzu-emu.org/)
// Copyright © 2022 Skyline Team and Contributors (https://github.com/skyline-emu/)

#include <range/v3/algorithm/any_of.hpp>
#include <soc/gm20b/engines/maxwell/types.h>
#include <soc/gm20b/engines/engine.h>
#include "macro_state.h"

namespace skyline::soc::gm20b {
    static bool AnyArgsDirty(span<GpfifoArgument> args) {
        return ranges::any_of(args, [](const GpfifoArgument &arg) { return arg.dirty; });
    }

    static bool TopologyRequiresConversion(engine::maxwell3d::type::DrawTopology topology) {
        switch (topology) {
            case engine::maxwell3d::type::DrawTopology::Quads:
            case engine::maxwell3d::type::DrawTopology::QuadStrip:
            case engine::maxwell3d::type::DrawTopology::Polygon:
                return true;
            default:
                return false;
        }
    }

    namespace macro_hle {
        bool DrawInstanced(size_t offset, span<GpfifoArgument> args, engine::MacroEngineBase *targetEngine, const std::function<void(void)> &flushCallback) {
            if (AnyArgsDirty(args))
                flushCallback();

            u32 instanceCount{targetEngine->ReadMethodFromMacro(0xD1B) & *args[2]};

            targetEngine->DrawInstanced(*args[0], *args[1], instanceCount, *args[3], *args[4]);
            return true;
        }

        bool DrawInstancedIndexedIndirect(size_t offset, span<GpfifoArgument> args, engine::MacroEngineBase *targetEngine, const std::function<void(void)> &flushCallback) {
            u32 topology{*args[0]};
            bool topologyConversion{TopologyRequiresConversion(static_cast<engine::maxwell3d::type::DrawTopology>(topology))};

            // If the indirect topology isn't supported flush and fallback to a non indirect draw
            if (topologyConversion && args[1].dirty)
                flushCallback();

            if (topologyConversion || !args[1].dirty) {
                u32 instanceCount{targetEngine->ReadMethodFromMacro(0xD1B) & *args[2]};
                targetEngine->DrawIndexedInstanced(topology, *args[1], instanceCount, *args[4], *args[3], *args[5]);
            } else {
                targetEngine->DrawIndexedIndirect(topology, span(args[1].argumentPtr, 5).cast<u8>(), 1, 0);
            }

            return true;
        }

        struct HleFunctionInfo {
            Function function;
            u64 size;
            u32 hash;
        };

        constexpr std::array<HleFunctionInfo, 0x4> functions{{
            {DrawInstanced, 0x12, 0x2FDD711},
            {DrawInstancedIndexedIndirect, 0x17, 0xDBC3B762},
            {DrawInstancedIndexedIndirect, 0x1F, 0xDA07F4E5} // This macro is the same as above but it writes draw params to a cbuf, which are unnecessary due to hades HLE
        }};

        static Function LookupFunction(span<u32> code) {
            for (const auto &function : functions) {
                if (function.size > code.size())
                    continue;

                auto macro{code.subspan(0, function.size)};
                if (XXH32(macro.data(), macro.size_bytes(), 0) == function.hash)
                    return function.function;
            }

            return {};
        }
    }

    void MacroState::Invalidate() {
        invalidatePending = true;
    }

    void MacroState::Execute(u32 position, span<GpfifoArgument> args, engine::MacroEngineBase *targetEngine, const std::function<void(void)> &flushCallback) {
        size_t offset{macroPositions[position]};
        static u32 gpuTraceMacroExecuteCount{};
        const bool traceMacroExecute{gpuTraceMacroExecuteCount < 32};
        if (traceMacroExecute) {
            LOGI("GPU trace: MacroState execute #{} (position: {}, code offset: 0x{:X}, arguments: {})",
                 ++gpuTraceMacroExecuteCount, position, offset, args.size());

            // Dump a bounded macro window. Do not stop at the first linear exit bit:
            // a branch can skip that instruction and reach a later exit.
            const size_t availableWords{offset < macroCode.size() ? macroCode.size() - offset : 0};
            size_t macroWindowWords{std::min<size_t>(availableWords, 64)};
            for (size_t macroOffset : macroPositions) {
                if (macroOffset > offset)
                    macroWindowWords = std::min(macroWindowWords, macroOffset - offset);
            }
            const size_t dumpWords{macroWindowWords};

            std::string macroWords;
            for (size_t i{}; i < dumpWords; ++i)
                macroWords += fmt::format("{}0x{:08X}", i ? ", " : "", macroCode[offset + i]);
            LOGI("GPU trace: MacroState words (position: {}, offset: 0x{:X}, dumped: {}, available: {}): [{}]",
                 position, offset, dumpWords, availableWords, macroWords);

            struct HleHashCandidate {
                size_t words;
                u32 expectedHash;
                const char *name;
            };
            constexpr std::array<HleHashCandidate, 3> candidates{{
                {0x12, 0x02FDD711, "DrawInstanced"},
                {0x17, 0xDBC3B762, "DrawInstancedIndexedIndirect"},
                {0x1F, 0xDA07F4E5, "DrawInstancedIndexedIndirectCbuf"}
            }};
            for (const auto &candidate : candidates) {
                if (candidate.words <= dumpWords) {
                    const u32 actualHash{XXH32(macroCode.data() + offset, candidate.words * sizeof(u32), 0)};
                    LOGI("GPU trace: MacroState HLE hash (position: {}, candidate: {}, words: {}, actual: 0x{:08X}, expected: 0x{:08X}, match: {})",
                         position, candidate.name, candidate.words, actualHash, candidate.expectedHash,
                         actualHash == candidate.expectedHash);
                }
            }
        }

        if (invalidatePending) {
            macroHleFunctions.fill({});
            invalidatePending = false;
        }

        auto &hleEntry{macroHleFunctions[position]};

        if (!hleEntry.valid) {
            hleEntry.function = macro_hle::LookupFunction(span(macroCode).subspan(offset));
            hleEntry.valid = true;
        }

        if (macroHleFunctions[position].function) {
            static u32 gpuTraceMacroHleCount{};
            if (gpuTraceMacroHleCount < 32) {
                LOGI("GPU trace: MacroState HLE dispatch #{} (position: {}, code offset: 0x{:X})",
                     ++gpuTraceMacroHleCount, position, offset);
            }
            if (macroHleFunctions[position].function(offset, args, targetEngine, flushCallback))
                return;
        }

        static u32 gpuTraceMacroInterpreterCount{};
        if (gpuTraceMacroInterpreterCount < 32) {
            LOGI("GPU trace: MacroState interpreter dispatch #{} (position: {}, code offset: 0x{:X}, arguments: {})",
                 ++gpuTraceMacroInterpreterCount, position, offset, args.size());
        }
        if (AnyArgsDirty(args))
            flushCallback();

        argumentStorage.resize(args.size());
        std::transform(args.begin(), args.end(), argumentStorage.begin(), [](GpfifoArgument arg) { return *arg; });
        macroInterpreter.Execute(offset, argumentStorage, targetEngine);
    }
}
