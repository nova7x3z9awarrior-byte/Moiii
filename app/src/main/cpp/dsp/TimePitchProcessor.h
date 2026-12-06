#pragma once

#include <vector>
#include "signalsmith-stretch/signalsmith-stretch.h"

namespace musicspeed {

// Real-time stereo Time-Stretcher & Pitch-Shifter powered by Signalsmith Stretch (v1.3.2),
// with bit-perfect Unity Bypass at 100% tempo / +0.00 pitch and smooth glitch-free transitions.
// All working buffers are pre-allocated in prepare() for real-time audio-thread safety.
class TimePitchProcessor {
public:
    void prepare(double sampleRate, int maxOutputFrames);
    void reset();

    void setParameters(float tempoRatio, float pitchSemitones);

    bool isUnityBypass() const;
    int getLatencyFrames() const;
    int getTailFlushFrames() const;

    // Exact number of input frames needed from the caller to produce [outputFrames] at the current tempo.
    int computeRequiredInputFrames(int outputFrames);

    // Processes [inputFramesAvailable] stereo interleaved frames into [outputFrames] stereo interleaved frames.
    // Returns the number of output frames written, and stores input frames consumed in [outInputFramesConsumed].
    int processChunk(
        const float* inputStereo,
        int inputFramesAvailable,
        float* outputStereo,
        int maxOutputFrames,
        int* outInputFramesConsumed
    );

    // Drains remaining Signalsmith Stretch STFT tail at EOF. Returns frames written (0 if bypassed or complete).
    int flushTail(float* outputStereo, int maxOutputFrames);

private:
    static constexpr int kMaxPlanarInFrames = 20480;
    static constexpr int kMaxPlanarOutFrames = 8192;
    static constexpr int kCrossfadeFrames = 128;

    void configureStretch();

    double sampleRate_ = 48000.0;
    int maxOutFrames_ = 4096;

    float targetTempoRatio_ = 1.0f;
    float targetPitchSemitones_ = 0.0f;
    float currentTempoRatio_ = 1.0f;
    float currentPitchSemitones_ = 0.0f;
    float appliedStretchPitch_ = 0.0f;

    bool inBypass_ = true;
    int crossfadeRemaining_ = 0;
    int tailRemainingFrames_ = 0;
    double inputFrameAccum_ = 0.0;

    signalsmith::stretch::SignalsmithStretch<float> stretch_;

    // Preallocated de-interleaved planar buffers (no audio-thread allocations)
    std::vector<float> inPlanarL_;
    std::vector<float> inPlanarR_;
    std::vector<float> outPlanarL_;
    std::vector<float> outPlanarR_;
    std::vector<float> fadeBuf_;
};

} // namespace musicspeed
