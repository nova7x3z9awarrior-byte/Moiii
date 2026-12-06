#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
#include "../dsp/DspMath.h"
#include "../dsp/EffectsChain.h"
#include "../dsp/TimePitchProcessor.h"

using namespace musicspeed;

static std::vector<float> generateStereoSine(double freqL, double freqR, int sampleRate, int frames, float amp = 0.5f) {
    std::vector<float> pcm(frames * 2);
    for (int i = 0; i < frames; ++i) {
        pcm[i * 2] = amp * std::sin(2.0f * kPi * static_cast<float>(freqL) * i / sampleRate);
        pcm[i * 2 + 1] = amp * std::sin(2.0f * kPi * static_cast<float>(freqR) * i / sampleRate);
    }
    return pcm;
}

static double measureGoertzelMagnitude(const float* stereo, int channel, int startFrame, int numFrames, double targetHz, int sampleRate) {
    const double omega = 2.0 * 3.14159265358979323846 * targetHz / sampleRate;
    const double coeff = 2.0 * std::cos(omega);
    double q0 = 0.0, q1 = 0.0, q2 = 0.0;
    for (int i = 0; i < numFrames; ++i) {
        const double x = stereo[(startFrame + i) * 2 + channel];
        q0 = coeff * q1 - q2 + x;
        q2 = q1;
        q1 = q0;
    }
    return std::sqrt(q1 * q1 + q2 * q2 - q1 * q2 * coeff);
}

int main() {
    constexpr int kSr = 48000;
    auto monoSine = generateStereoSine(440.0, 440.0, kSr, kSr * 2, 0.5f);
    auto dualSine = generateStereoSine(440.0, 1000.0, kSr, kSr * 2, 0.5f);

    // 1. Unity playback bypass: bit-exact pass-through & stereo channel preservation
    {
        TimePitchProcessor proc;
        proc.prepare(kSr, 1024);
        proc.setParameters(1.0f, 0.0f);
        assert(proc.isUnityBypass());
        assert(proc.getLatencyFrames() == 0);

        std::vector<float> out(2048);
        int consumed = 0;
        int produced = proc.processChunk(dualSine.data(), 4096, out.data(), 1024, &consumed);
        assert(produced == 1024);
        assert(consumed == 1024);
        for (int i = 0; i < produced * 2; ++i) {
            assert(std::abs(out[i] - dualSine[i]) < 1e-6f);
        }
    }

    // 2. Signalsmith Stretch Tempo Changes (15% .. 500%)
    const float tempos[] = {0.15f, 0.50f, 0.75f, 1.25f, 1.50f, 2.0f, 3.5f, 5.0f};
    for (float t : tempos) {
        TimePitchProcessor proc;
        proc.prepare(kSr, 1024);
        proc.setParameters(t, 0.0f);

        std::vector<float> out(2048);
        int inCursor = 0;
        int totalOut = 0;
        std::vector<float> rendered;
        rendered.reserve(32768 * 2);
        float maxAbs = 0.0f;

        for (int b = 0; b < 32; ++b) {
            const int req = proc.computeRequiredInputFrames(1024);
            if (inCursor + req >= kSr * 2) break;
            int consumed = 0;
            int produced = proc.processChunk(monoSine.data() + inCursor * 2, req, out.data(), 1024, &consumed);
            assert(produced > 0);
            assert(consumed > 0);
            inCursor += consumed;
            totalOut += produced;
            for (int i = 0; i < produced * 2; ++i) {
                assert(std::isfinite(out[i]));
                rendered.push_back(out[i]);
            }
        }
        assert(totalOut > 0);
        // Exclude Signalsmith's documented startup latency from the steady-state level check.
        const int latencyFrames = std::clamp(proc.getLatencyFrames(), 0, totalOut / 2 - 1);
        double energy = 0.0;
        const int measuredFrames = totalOut - latencyFrames;
        for (int frame = latencyFrames; frame < totalOut; ++frame) {
            const float left = rendered[frame * 2];
            const float right = rendered[frame * 2 + 1];
            maxAbs = std::max(maxAbs, std::max(std::abs(left), std::abs(right)));
            energy += static_cast<double>(left) * left + static_cast<double>(right) * right;
        }
        const double rms = std::sqrt(energy / (measuredFrames * 2));
        if (!(rms > 0.15 && maxAbs <= 0.90f)) {
            std::cerr << "Tempo DSP validation failed: tempo=" << t
                      << ", rms=" << rms << ", maxAbs=" << maxAbs
                      << ", latencyFrames=" << latencyFrames
                      << ", totalOut=" << totalOut << std::endl;
        }
        assert(rms > 0.15 && maxAbs <= 0.90f);
    }

    // 3. Signalsmith Stretch Pitch Shifts (-24..+24 st) & Pitch + Stereo Accuracy
    {
        TimePitchProcessor proc;
        proc.prepare(kSr, 1024);
        proc.setParameters(1.0f, 12.0f); // +1 octave: 440Hz (L) -> 880Hz, 1000Hz (R) -> 2000Hz

        std::vector<float> fullOut;
        fullOut.reserve(kSr * 2);
        std::vector<float> blockOut(2048);
        int cursor = 0;
        for (int b = 0; b < 24; ++b) {
            const int req = proc.computeRequiredInputFrames(1024);
            int consumed = 0;
            int produced = proc.processChunk(dualSine.data() + cursor * 2, req, blockOut.data(), 1024, &consumed);
            cursor += consumed;
            fullOut.insert(fullOut.end(), blockOut.begin(), blockOut.begin() + produced * 2);
        }
        const int framesOut = static_cast<int>(fullOut.size() / 2);
        assert(framesOut >= 16384);
        // Check steady tail after STFT pre-roll latency: L peaks at 880Hz, R peaks at 2000Hz (zero stereo collapse)
        const int checkStart = framesOut / 2;
        const int checkLen = 4096;
        const double magL880 = measureGoertzelMagnitude(fullOut.data(), 0, checkStart, checkLen, 880.0, kSr);
        const double magL440 = measureGoertzelMagnitude(fullOut.data(), 0, checkStart, checkLen, 440.0, kSr);
        const double magR2000 = measureGoertzelMagnitude(fullOut.data(), 1, checkStart, checkLen, 2000.0, kSr);
        const double magR880 = measureGoertzelMagnitude(fullOut.data(), 1, checkStart, checkLen, 880.0, kSr);
        assert(magL880 > magL440 * 4.0);
        assert(magR2000 > magR880 * 4.0);
    }

    const float pitches[] = {-24.0f, -12.0f, -3.5f, -0.5f, 0.5f, 5.0f, 12.0f, 24.0f};
    for (float p : pitches) {
        TimePitchProcessor proc;
        proc.prepare(kSr, 1024);
        proc.setParameters(1.0f, p);
        std::vector<float> out(2048);
        int cursor = 0;
        for (int b = 0; b < 8; ++b) {
            const int req = proc.computeRequiredInputFrames(1024);
            int consumed = 0;
            int produced = proc.processChunk(monoSine.data() + cursor * 2, req, out.data(), 1024, &consumed);
            assert(produced > 0);
            cursor += consumed;
            for (int i = 0; i < produced * 2; ++i) {
                assert(std::isfinite(out[i]));
                assert(std::abs(out[i]) <= 0.95f);
            }
        }
    }

    // 4. Combined Tempo + Pitch + Rapid Parameter Changes + Reset + EOF Tail Flush
    {
        TimePitchProcessor proc;
        proc.prepare(kSr, 1024);
        std::vector<float> out(2048);
        int cursor = 0;
        const float rapidTempos[] = {1.0f, 1.15f, 1.35f, 0.85f, 1.0f, 1.0f, 0.70f, 1.50f};
        const float rapidPitches[] = {0.0f, 2.0f, -3.0f, 1.5f, 0.0f, 0.0f, -5.0f, 4.0f};

        for (int b = 0; b < 8; ++b) {
            proc.setParameters(rapidTempos[b], rapidPitches[b]);
            const int req = proc.computeRequiredInputFrames(1024);
            int consumed = 0;
            int produced = proc.processChunk(monoSine.data() + cursor * 2, req, out.data(), 1024, &consumed);
            assert(produced > 0);
            cursor += consumed;
            for (int i = 0; i < produced * 2; ++i) {
                assert(std::isfinite(out[i]));
                assert(std::abs(out[i]) <= 1.0f);
            }
        }

        // Verify tail flush drains cleanly without NaN/Inf
        int totalFlushed = 0;
        for (int f = 0; f < 16; ++f) {
            int flushed = proc.flushTail(out.data(), 1024);
            if (flushed <= 0) break;
            totalFlushed += flushed;
            for (int i = 0; i < flushed * 2; ++i) {
                assert(std::isfinite(out[i]));
            }
        }
        assert(totalFlushed > 0);

        proc.reset();
        assert(proc.flushTail(out.data(), 1024) == 0);
    }

    // 5. EffectsChain: OFF mode preserves [-1..1] transparently; Reverb ON stays bounded
    {
        EffectsChain fx;
        fx.prepare(kSr);
        ReverbParams offParams;
        offParams.enabled = false;
        fx.setReverbParams(offParams);

        auto clean = generateStereoSine(440.0, 660.0, kSr, 2048, 0.7f);
        auto copy = clean;
        fx.processStereoInterleaved(copy.data(), 2048);
        for (size_t i = 0; i < copy.size(); ++i) {
            assert(std::abs(copy[i] - clean[i]) < 1e-6f);
        }

        ReverbParams rp;
        rp.enabled = true;
        rp.roomSize = 0.76f;
        rp.damping = 0.40f;
        rp.mix = 0.34f;
        fx.setReverbParams(rp);
        fx.processStereoInterleaved(copy.data(), 2048);
        for (float v : copy) {
            assert(std::isfinite(v));
            assert(std::abs(v) <= 1.0f);
        }
    }

    std::cout << "All C++17 Signalsmith Stretch & DSP tests passed!" << std::endl;
    return 0;
}
