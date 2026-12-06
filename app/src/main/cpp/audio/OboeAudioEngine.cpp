#include "OboeAudioEngine.h"
#include "../dsp/DspMath.h"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace musicspeed {

OboeAudioEngine::OboeAudioEngine() {
    ringBuf_.assign(static_cast<size_t>(kRingCapacityFrames) * 2, 0.0f);
    rawReadBuf_.assign(kMaxStagingFrames * 2, 0.0f);
    processedBuf_.assign(kMaxStagingFrames * 2, 0.0f);
    timePitch_.prepare(48000.0, 4096);
    effects_.prepare(48000.0);
}

OboeAudioEngine::~OboeAudioEngine() {
    closeStream();
}

bool OboeAudioEngine::openStreamWithFallback(int preferredSampleRate, int framesPerBurst) {
    struct Attempt {
        oboe::AudioApi api;
        oboe::PerformanceMode perfMode;
    };
    const Attempt attempts[] = {
        {oboe::AudioApi::Unspecified, oboe::PerformanceMode::LowLatency},
        {oboe::AudioApi::Unspecified, oboe::PerformanceMode::None},
        {oboe::AudioApi::OpenSLES, oboe::PerformanceMode::None}
    };

    for (const auto& attempt : attempts) {
        oboe::AudioStreamBuilder builder;
        builder.setDirection(oboe::Direction::Output)
               ->setAudioApi(attempt.api)
               ->setPerformanceMode(attempt.perfMode)
               ->setSharingMode(oboe::SharingMode::Shared)
               ->setFormat(oboe::AudioFormat::Float)
               ->setChannelCount(oboe::ChannelCount::Stereo)
               ->setUsage(oboe::Usage::Media)
               ->setContentType(oboe::ContentType::Music)
               ->setDataCallback(this)
               ->setErrorCallback(this);

        if (preferredSampleRate > 0) {
            builder.setSampleRate(preferredSampleRate);
        }
        if (framesPerBurst > 0) {
            builder.setFramesPerDataCallback(framesPerBurst);
        }

        std::shared_ptr<oboe::AudioStream> candidate;
        if (builder.openStream(candidate) == oboe::Result::OK && candidate) {
            // Tune Oboe buffer to 3 bursts to balance low latency and xRun immunity on mobile SoCs
            const int32_t burst = std::max(1, candidate->getFramesPerBurst());
            const int32_t cap = std::max(burst, candidate->getBufferCapacityInFrames());
            const int32_t desired = std::min(cap, burst * 3);
            candidate->setBufferSizeInFrames(desired);
            stream_ = candidate;
            return true;
        }
    }
    return false;
}

bool OboeAudioEngine::initStream(int preferredSampleRate, int framesPerBurst) {
    std::lock_guard<std::mutex> slock(streamMutex_);
    if (stream_) {
        stream_->stop();
        stream_->close();
        stream_.reset();
    }
    streamDisconnected_.store(false);

    if (!openStreamWithFallback(preferredSampleRate, framesPerBurst) || !stream_) {
        return false;
    }

    const int sr = std::max(8000, stream_->getSampleRate());
    streamSampleRate_.store(sr);
    {
        std::lock_guard<std::mutex> dlock(dataMutex_);
        timePitch_.prepare(sr, 4096);
        effects_.prepare(sr);
    }
    paramsDirty_.store(true);

    const oboe::Result startRes = stream_->requestStart();
    if (startRes != oboe::Result::OK) {
        stream_->close();
        stream_.reset();
        return false;
    }

    auto latencyRes = stream_->calculateLatencyMillis();
    if (latencyRes) {
        cachedLatencyMs_.store(latencyRes.value());
    }
    return true;
}

void OboeAudioEngine::closeStream() {
    isPlaying_.store(false);
    std::lock_guard<std::mutex> slock(streamMutex_);
    if (stream_) {
        stream_->stop();
        stream_->close();
        stream_.reset();
    }
}

bool OboeAudioEngine::isStreamOpen() const {
    std::lock_guard<std::mutex> slock(streamMutex_);
    return stream_ != nullptr;
}

double OboeAudioEngine::getOutputLatencyMs() const {
    return cachedLatencyMs_.load();
}

int64_t OboeAudioEngine::getUnderrunCount() const {
    return cachedXRuns_.load();
}

bool OboeAudioEngine::consumeStreamDisconnected() {
    return streamDisconnected_.exchange(false);
}

void OboeAudioEngine::beginStreamingTrack(int sampleRate, int64_t estimatedTotalFrames) {
    isPlaying_.store(false);
    std::lock_guard<std::mutex> lock(dataMutex_);
    sourceSampleRate_.store(std::max(8000, sampleRate));
    ringStartFrame_ = 0;
    ringWriteFrame_ = 0;
    expectedTotalFrames_ = std::max<int64_t>(0, estimatedTotalFrames);
    eofReached_ = false;
    currentFrame_.store(0);
    trackFinished_.store(false);
    timePitch_.prepare(sourceSampleRate_.load(), 4096);
    effects_.prepare(sourceSampleRate_.load());
    paramsDirty_.store(true);
}

void OboeAudioEngine::pushStreamPcm(const float* stereoPcm, int numFrames) {
    if (!stereoPcm || numFrames <= 0) return;
    std::lock_guard<std::mutex> lock(dataMutex_);

    const int64_t cap = kRingCapacityFrames;
    int offset = 0;
    int remaining = numFrames;
    if (remaining > cap) {
        offset = remaining - static_cast<int>(cap);
        remaining = static_cast<int>(cap);
        ringWriteFrame_ += offset;
    }

    int64_t writeIdx = ringWriteFrame_ % cap;
    const int64_t firstPart = std::min<int64_t>(remaining, cap - writeIdx);
    std::memcpy(
        ringBuf_.data() + writeIdx * 2,
        stereoPcm + offset * 2,
        static_cast<size_t>(firstPart) * 2 * sizeof(float)
    );
    const int64_t secondPart = remaining - firstPart;
    if (secondPart > 0) {
        std::memcpy(
            ringBuf_.data(),
            stereoPcm + (offset + firstPart) * 2,
            static_cast<size_t>(secondPart) * 2 * sizeof(float)
        );
    }

    ringWriteFrame_ += remaining;
    if (ringWriteFrame_ - ringStartFrame_ > cap) {
        ringStartFrame_ = ringWriteFrame_ - cap;
    }
    if (expectedTotalFrames_ < ringWriteFrame_) {
        expectedTotalFrames_ = ringWriteFrame_;
    }
}

void OboeAudioEngine::markStreamEof() {
    std::lock_guard<std::mutex> lock(dataMutex_);
    eofReached_ = true;
    expectedTotalFrames_ = ringWriteFrame_;
}

void OboeAudioEngine::resetForSeek(int64_t targetFrame) {
    std::lock_guard<std::mutex> lock(dataMutex_);
    const int64_t clamped = std::max<int64_t>(0, targetFrame);
    ringStartFrame_ = clamped;
    ringWriteFrame_ = clamped;
    eofReached_ = false;
    currentFrame_.store(clamped);
    trackFinished_.store(false);
    timePitch_.reset();
    effects_.reset();
}

bool OboeAudioEngine::seekInBufferIfAvailable(double positionMs) {
    std::lock_guard<std::mutex> lock(dataMutex_);
    const int sr = sourceSampleRate_.load();
    const int64_t target = std::max<int64_t>(0, static_cast<int64_t>((positionMs * 0.001) * sr));
    const int64_t minAvailNeeded = eofReached_ ? 0 : 2048;
    if (target >= ringStartFrame_ && target + minAvailNeeded <= ringWriteFrame_) {
        currentFrame_.store(target);
        trackFinished_.store(false);
        timePitch_.reset();
        effects_.reset();
        return true;
    }
    return false;
}

double OboeAudioEngine::getBufferedAheadMs() const {
    std::lock_guard<std::mutex> lock(dataMutex_);
    const int sr = std::max(8000, sourceSampleRate_.load());
    const int64_t ahead = std::max<int64_t>(0, ringWriteFrame_ - currentFrame_.load());
    return (static_cast<double>(ahead) / static_cast<double>(sr)) * 1000.0;
}

void OboeAudioEngine::loadTrackPcm(const float* stereoPcm, int numFrames, int sampleRate) {
    beginStreamingTrack(sampleRate, numFrames);
    if (stereoPcm && numFrames > 0) {
        pushStreamPcm(stereoPcm, numFrames);
    }
    markStreamEof();
}

void OboeAudioEngine::clearTrack() {
    isPlaying_.store(false);
    std::lock_guard<std::mutex> lock(dataMutex_);
    ringStartFrame_ = 0;
    ringWriteFrame_ = 0;
    expectedTotalFrames_ = 0;
    eofReached_ = false;
    currentFrame_.store(0);
    trackFinished_.store(false);
}

bool OboeAudioEngine::play(bool allowWithoutOboe) {
    {
        std::lock_guard<std::mutex> dlock(dataMutex_);
        if (eofReached_ && ringWriteFrame_ > 0 && currentFrame_.load() >= ringWriteFrame_) {
            currentFrame_.store(ringStartFrame_);
            timePitch_.reset();
            effects_.reset();
        }
    }
    trackFinished_.store(false);

    if (allowWithoutOboe) {
        isPlaying_.store(true);
        return true;
    }

    bool streamReady = false;
    {
        std::lock_guard<std::mutex> slock(streamMutex_);
        if (stream_) {
            const auto state = stream_->getState();
            if (state == oboe::StreamState::Started || state == oboe::StreamState::Starting) {
                streamReady = true;
            } else if (state == oboe::StreamState::Paused || state == oboe::StreamState::Pausing ||
                       state == oboe::StreamState::Open || state == oboe::StreamState::Stopped) {
                streamReady = (stream_->requestStart() == oboe::Result::OK);
            }
        }
    }

    if (!streamReady) {
        const int targetSr = streamSampleRate_.load() > 0 ? streamSampleRate_.load() : sourceSampleRate_.load();
        streamReady = initStream(targetSr, 0);
    }

    isPlaying_.store(streamReady);
    return streamReady;
}

void OboeAudioEngine::pause() {
    isPlaying_.store(false);
}

void OboeAudioEngine::stop() {
    isPlaying_.store(false);
    currentFrame_.store(0);
    std::lock_guard<std::mutex> lock(dataMutex_);
    timePitch_.reset();
    effects_.reset();
}

void OboeAudioEngine::seekToMs(double positionMs) {
    seekInBufferIfAvailable(positionMs);
}

double OboeAudioEngine::getPositionMs() const {
    const int sr = std::max(8000, sourceSampleRate_.load());
    return (static_cast<double>(currentFrame_.load()) / static_cast<double>(sr)) * 1000.0;
}

double OboeAudioEngine::getDurationMs() const {
    std::lock_guard<std::mutex> lock(dataMutex_);
    const int sr = std::max(8000, sourceSampleRate_.load());
    return (static_cast<double>(expectedTotalFrames_) / static_cast<double>(sr)) * 1000.0;
}

bool OboeAudioEngine::consumeTrackFinished() {
    return trackFinished_.exchange(false);
}

void OboeAudioEngine::setTimePitchParams(float tempoPercent, float pitchSemitones) {
    std::lock_guard<std::mutex> lock(paramMutex_);
    tempoRatio_ = clampf(tempoPercent / 100.0f, 0.15f, 5.0f);
    pitchSemitones_ = clampf(pitchSemitones, -24.0f, 24.0f);
    paramsDirty_.store(true);
}

void OboeAudioEngine::setReverbParams(bool enabled, float roomSize, float damping, float mix) {
    std::lock_guard<std::mutex> lock(paramMutex_);
    reverbParams_.enabled = enabled;
    reverbParams_.roomSize = clampf(roomSize, 0.0f, 1.0f);
    reverbParams_.damping = clampf(damping, 0.0f, 1.0f);
    reverbParams_.mix = clampf(mix, 0.0f, 1.0f);
    paramsDirty_.store(true);
}

void OboeAudioEngine::applyPendingParams() {
    if (!paramsDirty_.load()) return;
    std::unique_lock<std::mutex> lock(paramMutex_, std::try_to_lock);
    if (!lock.owns_lock()) return;

    timePitch_.setParameters(tempoRatio_, pitchSemitones_);
    effects_.setReverbParams(reverbParams_);
    paramsDirty_.store(false);
}

int OboeAudioEngine::readRingFramesLocked(int64_t startFrame, float* dstStereo, int numFrames) const {
    if (numFrames <= 0 || startFrame < ringStartFrame_ || startFrame >= ringWriteFrame_) {
        return 0;
    }
    const int64_t avail = ringWriteFrame_ - startFrame;
    const int toRead = static_cast<int>(std::min<int64_t>(numFrames, avail));
    if (toRead <= 0) return 0;

    const int64_t cap = kRingCapacityFrames;
    const int64_t readIdx = startFrame % cap;
    const int64_t firstPart = std::min<int64_t>(toRead, cap - readIdx);
    std::memcpy(dstStereo, ringBuf_.data() + readIdx * 2, static_cast<size_t>(firstPart) * 2 * sizeof(float));

    const int64_t secondPart = toRead - firstPart;
    if (secondPart > 0) {
        std::memcpy(dstStereo + firstPart * 2, ringBuf_.data(), static_cast<size_t>(secondPart) * 2 * sizeof(float));
    }
    return toRead;
}

int OboeAudioEngine::renderAudioBlock(float* outStereo, int numFrames) {
    if (!outStereo || numFrames <= 0) return 0;
    std::memset(outStereo, 0, static_cast<size_t>(numFrames) * 2 * sizeof(float));

    applyPendingParams();

    if (!isPlaying_.load()) {
        return 0;
    }

    std::unique_lock<std::mutex> lock(dataMutex_, std::try_to_lock);
    if (!lock.owns_lock()) {
        return 0;
    }

    const int framesToProcess = std::min(numFrames, 8192);
    int64_t pos = std::max(ringStartFrame_, currentFrame_.load());
    const int64_t avail = ringWriteFrame_ - pos;

    int produced = 0;

    if (avail > 0) {
        const int need = std::min(
            kMaxStagingFrames,
            timePitch_.computeRequiredInputFrames(framesToProcess)
        );
        const int got = readRingFramesLocked(pos, rawReadBuf_.data(), std::max(1, need));
        if (got > 0) {
            int consumed = 0;
            produced = timePitch_.processChunk(
                rawReadBuf_.data(),
                got,
                processedBuf_.data(),
                framesToProcess,
                &consumed
            );
            const int actualConsumed = std::min(got, std::max(0, consumed));
            const int64_t nextPos = pos + actualConsumed;
            currentFrame_.store(nextPos);

            // If we hit end-of-stream and still have space in this audio callback, drain Signalsmith tail
            if (eofReached_ && nextPos >= ringWriteFrame_ && produced < framesToProcess) {
                const int extraTail = timePitch_.flushTail(
                    processedBuf_.data() + produced * 2,
                    framesToProcess - produced
                );
                produced += extraTail;
            }
        }
    } else if (eofReached_) {
        // Drain remaining Signalsmith Stretch STFT tail cleanly before reporting track completion
        produced = timePitch_.flushTail(processedBuf_.data(), framesToProcess);
        if (produced <= 0 && ringWriteFrame_ > 0) {
            isPlaying_.store(false);
            trackFinished_.store(true);
            return 0;
        }
    }

    if (produced > 0) {
        effects_.processStereoInterleaved(processedBuf_.data(), produced);
        std::memcpy(outStereo, processedBuf_.data(), static_cast<size_t>(produced) * 2 * sizeof(float));
    }
    return produced;
}

oboe::DataCallbackResult OboeAudioEngine::onAudioReady(
    oboe::AudioStream* audioStream,
    void* audioData,
    int32_t numFrames
) {
    callbackCount_.fetch_add(1);
    auto* out = static_cast<float*>(audioData);
    renderAudioBlock(out, numFrames);

    if (audioStream) {
        auto xruns = audioStream->getXRunCount();
        if (xruns) {
            cachedXRuns_.store(xruns.value());
        }
        if ((callbackCount_.load() & 63) == 1) {
            auto lat = audioStream->calculateLatencyMillis();
            if (lat) {
                cachedLatencyMs_.store(lat.value());
            }
        }
    }
    return oboe::DataCallbackResult::Continue;
}

void OboeAudioEngine::onErrorAfterClose(oboe::AudioStream* /*audioStream*/, oboe::Result /*error*/) {
    // Never block or reacquire stream locks on Oboe's error thread; signal coordinator to recover cleanly.
    streamDisconnected_.store(true);
}

} // namespace musicspeed
