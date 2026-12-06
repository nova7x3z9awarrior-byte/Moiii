package com.example.musicspeed.playback

import android.content.Context
import android.media.AudioFormat
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.coroutines.withTimeoutOrNull
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicLong
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

data class TrackMetadataInfo(
    val durationMs: Long,
    val sampleRate: Int,
    val channels: Int,
    val mimeType: String
)

class StreamingDecodeController {
    private val pendingSeekMs = AtomicLong(-1L)
    private val wakeChannel = Channel<Unit>(Channel.CONFLATED)

    fun requestSeek(positionMs: Long) {
        pendingSeekMs.set(positionMs.coerceAtLeast(0L))
        wakeChannel.trySend(Unit)
    }

    internal fun pollSeekMs(): Long = pendingSeekMs.getAndSet(-1L)

    internal suspend fun awaitWakeSignal() {
        wakeChannel.receive()
    }
}

/**
 * High-quality 16-tap Lanczos-8 windowed-sinc stereo resampler with a 256-phase LUT
 * and stateful cross-buffer history to preserve seamless phase and frequency response
 * across MediaCodec output buffers.
 */
class SincStereoResampler(
    val srcRate: Int,
    val dstRate: Int
) {
    companion object {
        private const val KERNEL_RADIUS = 8
        private const val TAPS = KERNEL_RADIUS * 2 // 16 taps
        private const val LUT_PHASES = 256
    }

    private val ratio: Double = srcRate.toDouble() / dstRate.toDouble()
    private val cutoff: Double = min(1.0, dstRate.toDouble() / srcRate.toDouble())
    private val table = Array(LUT_PHASES + 1) { FloatArray(TAPS) }

    // Continuous lookback + staging buffer so tap windows never break at buffer boundaries
    private var ringStereo = FloatArray(4096 * 2)
    private var ringFrames = 0
    private var nextInputPos: Double = 0.0

    init {
        for (p in 0..LUT_PHASES) {
            val frac = p.toDouble() / LUT_PHASES.toDouble()
            var sum = 0.0
            val weights = table[p]
            for (k in 0 until TAPS) {
                val tapOffset = k - (KERNEL_RADIUS - 1) // [-7 .. +8]
                val x = (tapOffset.toDouble() - frac)
                val sx = x * cutoff
                val sinc = if (abs(sx) < 1e-7) 1.0 else sin(PI * sx) / (PI * sx)
                val lx = x / KERNEL_RADIUS.toDouble()
                val win = if (abs(lx) >= 1.0) {
                    0.0
                } else if (abs(lx) < 1e-7) {
                    1.0
                } else {
                    sin(PI * lx) / (PI * lx)
                }
                val w = sinc * win * cutoff
                weights[k] = w.toFloat()
                sum += w
            }
            if (abs(sum) > 1e-9) {
                val inv = (1.0 / sum).toFloat()
                for (k in 0 until TAPS) {
                    weights[k] *= inv
                }
            }
        }
        reset()
    }

    fun reset() {
        // Seed initial left-padding zeros so index 0 has clean support immediately
        ringStereo.fill(0f, 0, (KERNEL_RADIUS - 1) * 2)
        ringFrames = KERNEL_RADIUS - 1
        nextInputPos = (KERNEL_RADIUS - 1).toDouble()
    }

    fun processChunk(
        srcStereo: FloatArray,
        srcFrames: Int,
        emitStereoChunk: (chunk: FloatArray, frames: Int) -> Unit,
        scratchOut: FloatArray
    ) {
        if (srcFrames <= 0) return

        val neededRingFrames = ringFrames + srcFrames
        if (ringStereo.size < neededRingFrames * 2) {
            ringStereo = ringStereo.copyOf(max(neededRingFrames * 2, ringStereo.size * 2))
        }
        System.arraycopy(srcStereo, 0, ringStereo, ringFrames * 2, srcFrames * 2)
        ringFrames = neededRingFrames

        val maxScratchFrames = scratchOut.size / 2
        var outCount = 0

        // Leave KERNEL_RADIUS future frames intact until next chunk
        val playableLimit = (ringFrames - KERNEL_RADIUS - 1).toDouble()
        while (nextInputPos < playableLimit) {
            val baseIdx = nextInputPos.toInt()
            val frac = nextInputPos - baseIdx
            val lutIdx = (frac * LUT_PHASES + 0.5).toInt().coerceIn(0, LUT_PHASES)
            val weights = table[lutIdx]

            var accL = 0f
            var accR = 0f
            val startIdx = baseIdx - (KERNEL_RADIUS - 1)
            for (k in 0 until TAPS) {
                val sampleIdx = (startIdx + k) * 2
                val w = weights[k]
                accL += ringStereo[sampleIdx] * w
                accR += ringStereo[sampleIdx + 1] * w
            }

            scratchOut[outCount * 2] = accL.coerceIn(-1f, 1f)
            scratchOut[outCount * 2 + 1] = accR.coerceIn(-1f, 1f)
            outCount++

            if (outCount >= maxScratchFrames) {
                emitStereoChunk(scratchOut, outCount)
                outCount = 0
            }

            nextInputPos += ratio
        }

        if (outCount > 0) {
            emitStereoChunk(scratchOut, outCount)
        }

        // Shift consumed frames out, keeping exact overlap tail for next chunk
        val keepFrom = max(0, nextInputPos.toInt() - (KERNEL_RADIUS - 1))
        if (keepFrom > 0 && keepFrom <= ringFrames) {
            val remain = ringFrames - keepFrom
            if (remain > 0) {
                System.arraycopy(ringStereo, keepFrom * 2, ringStereo, 0, remain * 2)
            }
            ringFrames = remain
            nextInputPos -= keepFrom.toDouble()
        }
    }

    fun flushRemaining(
        emitStereoChunk: (chunk: FloatArray, frames: Int) -> Unit,
        scratchOut: FloatArray
    ) {
        val zeros = FloatArray(KERNEL_RADIUS * 2)
        processChunk(zeros, KERNEL_RADIUS, emitStereoChunk, scratchOut)
    }
}

object AudioDecoder {
    private const val TAG = "AudioDecoder"
    private const val INITIAL_READY_FRAMES = 22_050 // ~0.46s @ 48kHz -> rapid playback startup
    private const val PUSH_BATCH_FRAMES = 4_096
    private const val MAX_STALL_ITERATIONS = 450 // ~4.5s max codec stall before failing safely

    /**
     * Validates that the URI points to a readable, non-empty audio file and extracts format metadata.
     */
    fun validateAndInspect(context: Context, uriString: String): TrackMetadataInfo {
        require(uriString.isNotBlank()) { "Audio file URI is empty" }
        val uri = Uri.parse(uriString)
        val extractor = MediaExtractor()
        var pfd: ParcelFileDescriptor? = null

        try {
            pfd = openValidatedSource(context, uri, extractor)

            var audioTrackIndex = -1
            var inputFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("audio/")) {
                    audioTrackIndex = i
                    inputFormat = fmt
                    break
                }
            }
            require(audioTrackIndex >= 0 && inputFormat != null) {
                "Unsupported file: no audio stream found"
            }

            val mime = inputFormat.getString(MediaFormat.KEY_MIME) ?: "audio/unknown"
            val sampleRate = if (inputFormat.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                inputFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            } else 44100
            val channels = if (inputFormat.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                inputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            } else 2
            val durationUs = if (inputFormat.containsKey(MediaFormat.KEY_DURATION)) {
                inputFormat.getLong(MediaFormat.KEY_DURATION)
            } else 0L

            require(sampleRate in 8000..192000) { "Unsupported sample rate: $sampleRate Hz" }
            require(channels in 1..8) { "Unsupported channel count: $channels" }

            return TrackMetadataInfo(
                durationMs = (durationUs / 1000L).coerceAtLeast(0L),
                sampleRate = sampleRate,
                channels = channels,
                mimeType = mime
            )
        } catch (e: Exception) {
            Log.w(TAG, "Audio validation failed: ${e.javaClass.simpleName}: ${e.message}")
            throw e
        } finally {
            runCatching { extractor.release() }
            runCatching { pfd?.close() }
        }
    }

    /**
     * Streams decoded stereo PCM chunks directly to the native audio engine ring buffer.
     * Preserves bit-exact source audio when [srcSampleRate == targetSampleRate], and uses a
     * 16-tap Lanczos windowed-sinc resampler otherwise.
     */
    suspend fun streamDecodeToEngine(
        context: Context,
        uriString: String,
        targetSampleRate: Int,
        controller: StreamingDecodeController,
        shouldPauseProduction: () -> Boolean,
        onMetadata: (durationMs: Long, estimatedTargetFrames: Long) -> Unit,
        onPushChunk: (pcmStereo: FloatArray, numFrames: Int) -> Unit,
        onInitialReady: () -> Unit,
        onSeekReset: (actualTargetFrame: Long) -> Unit,
        onEofReached: () -> Unit
    ) = withContext(Dispatchers.IO) {
        val uri = Uri.parse(uriString)
        val extractor = MediaExtractor()
        var pfd: ParcelFileDescriptor? = null

        try {
            pfd = openValidatedSource(context, uri, extractor)

            var audioTrackIndex = -1
            var inputFormat: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("audio/")) {
                    audioTrackIndex = i
                    inputFormat = fmt
                    break
                }
            }
            require(audioTrackIndex >= 0 && inputFormat != null) {
                "Unsupported file: no audio track found"
            }

            extractor.selectTrack(audioTrackIndex)
            val mime = inputFormat.getString(MediaFormat.KEY_MIME)
                ?: throw IllegalArgumentException("Missing audio MIME type")

            var srcSampleRate = if (inputFormat.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                inputFormat.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            } else targetSampleRate
            var srcChannels = if (inputFormat.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                inputFormat.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            } else 2
            var pcmEncoding = if (inputFormat.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                inputFormat.getInteger(MediaFormat.KEY_PCM_ENCODING)
            } else AudioFormat.ENCODING_PCM_16BIT

            val durationUs = if (inputFormat.containsKey(MediaFormat.KEY_DURATION)) {
                inputFormat.getLong(MediaFormat.KEY_DURATION)
            } else 0L
            val durationMs = (durationUs / 1000L).coerceAtLeast(0L)
            val estimatedTargetFrames = ((durationMs / 1000.0) * targetSampleRate).toLong().coerceAtLeast(0L)
            onMetadata(durationMs, estimatedTargetFrames)

            val codec = try {
                MediaCodec.createDecoderByType(mime).apply {
                    configure(inputFormat, null, null, 0)
                    start()
                }
            } catch (e: Exception) {
                Log.e(TAG, "MediaCodec init failure for $mime", e)
                throw IllegalStateException("Cannot initialize audio decoder for $mime: ${e.message}", e)
            }

            val bufferInfo = MediaCodec.BufferInfo()
            var inputDone = false
            var outputDone = false
            var initialReadyFired = false
            var totalDecodedTargetFrames = 0L
            var noProgressCount = 0

            val stagingStereo = FloatArray(PUSH_BATCH_FRAMES * 2)
            var stagingFrames = 0
            var decodeScratch = FloatArray(PUSH_BATCH_FRAMES * 2)
            val resamplerScratch = FloatArray(PUSH_BATCH_FRAMES * 2)

            var activeResampler: SincStereoResampler? =
                if (srcSampleRate != targetSampleRate) SincStereoResampler(srcSampleRate, targetSampleRate) else null

            fun flushStaging() {
                if (stagingFrames > 0) {
                    onPushChunk(stagingStereo, stagingFrames)
                    totalDecodedTargetFrames += stagingFrames
                    stagingFrames = 0
                    if (!initialReadyFired && totalDecodedTargetFrames >= INITIAL_READY_FRAMES) {
                        initialReadyFired = true
                        onInitialReady()
                    }
                }
            }

            fun enqueueTargetFrames(chunk: FloatArray, frameCount: Int) {
                var off = 0
                while (off < frameCount) {
                    val copy = min(PUSH_BATCH_FRAMES - stagingFrames, frameCount - off)
                    System.arraycopy(chunk, off * 2, stagingStereo, stagingFrames * 2, copy * 2)
                    stagingFrames += copy
                    off += copy
                    if (stagingFrames >= PUSH_BATCH_FRAMES) {
                        flushStaging()
                    }
                }
            }

            try {
                while (true) {
                    currentCoroutineContext().ensureActive()

                    // Handle pending seek instantaneously (mid-stream, while paused, or after EOF)
                    val seekMs = controller.pollSeekMs()
                    if (seekMs >= 0L) {
                        val seekUs = seekMs * 1000L
                        extractor.seekTo(seekUs, MediaExtractor.SEEK_TO_PREVIOUS_SYNC)
                        runCatching { codec.flush() }
                        val actualUs = extractor.sampleTime.coerceAtLeast(0L)
                        val actualFrame = ((actualUs / 1_000_000.0) * targetSampleRate).toLong().coerceAtLeast(0L)
                        stagingFrames = 0
                        activeResampler?.reset()
                        inputDone = false
                        outputDone = false
                        noProgressCount = 0
                        onSeekReset(actualFrame)
                        continue
                    }

                    if (outputDone) {
                        activeResampler?.flushRemaining(::enqueueTargetFrames, resamplerScratch)
                        flushStaging()
                        if (!initialReadyFired) {
                            if (totalDecodedTargetFrames <= 0L) {
                                throw IllegalStateException("Audio file produced no playable audio frames")
                            }
                            initialReadyFired = true
                            onInitialReady()
                        }
                        onEofReached()

                        // Zero-CPU suspension until a seek arrives or track job is cancelled
                        while (true) {
                            currentCoroutineContext().ensureActive()
                            val pending = controller.pollSeekMs()
                            if (pending >= 0L) {
                                controller.requestSeek(pending)
                                break
                            }
                            controller.awaitWakeSignal()
                        }
                        continue
                    }

                    // Ring buffer lookahead pacing (>= 14s buffered): wake immediately if seek arrives
                    if (initialReadyFired && shouldPauseProduction()) {
                        withTimeoutOrNull(35L) {
                            controller.awaitWakeSignal()
                        }
                        continue
                    }

                    var madeProgress = false

                    if (!inputDone) {
                        val inIdx = codec.dequeueInputBuffer(10_000)
                        if (inIdx >= 0) {
                            val inBuf = codec.getInputBuffer(inIdx)
                            if (inBuf != null) {
                                val sampleSize = extractor.readSampleData(inBuf, 0)
                                if (sampleSize < 0) {
                                    codec.queueInputBuffer(
                                        inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM
                                    )
                                    inputDone = true
                                } else {
                                    val pts = extractor.sampleTime.coerceAtLeast(0L)
                                    codec.queueInputBuffer(inIdx, 0, sampleSize, pts, 0)
                                    extractor.advance()
                                }
                                madeProgress = true
                            }
                        }
                    }

                    val outIdx = codec.dequeueOutputBuffer(bufferInfo, 10_000)
                    when {
                        outIdx >= 0 -> {
                            val outBuf = codec.getOutputBuffer(outIdx)
                            if (outBuf != null && bufferInfo.size > 0) {
                                val srcFrames = estimateStereoFrames(bufferInfo.size, srcChannels, pcmEncoding)
                                if (srcFrames > 0) {
                                    if (decodeScratch.size < srcFrames * 2) {
                                        decodeScratch = FloatArray(srcFrames * 2)
                                    }
                                    val decodedFrames = decodePcmBufferToStereoFloatInto(
                                        buffer = outBuf,
                                        offset = bufferInfo.offset,
                                        size = bufferInfo.size,
                                        channels = srcChannels,
                                        pcmEncoding = pcmEncoding,
                                        outStereo = decodeScratch
                                    )
                                    if (decodedFrames > 0) {
                                        madeProgress = true
                                        val resampler = activeResampler
                                        if (resampler == null) {
                                            enqueueTargetFrames(decodeScratch, decodedFrames)
                                        } else {
                                            resampler.processChunk(
                                                decodeScratch,
                                                decodedFrames,
                                                ::enqueueTargetFrames,
                                                resamplerScratch
                                            )
                                        }
                                    }
                                }
                            }
                            codec.releaseOutputBuffer(outIdx, false)
                            if ((bufferInfo.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                                outputDone = true
                                madeProgress = true
                            }
                        }
                        outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED -> {
                            val newFmt = codec.outputFormat
                            if (newFmt.containsKey(MediaFormat.KEY_SAMPLE_RATE)) {
                                srcSampleRate = newFmt.getInteger(MediaFormat.KEY_SAMPLE_RATE).coerceIn(8000, 192000)
                            }
                            if (newFmt.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                                srcChannels = newFmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceIn(1, 8)
                            }
                            if (newFmt.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                                pcmEncoding = newFmt.getInteger(MediaFormat.KEY_PCM_ENCODING)
                            }
                            activeResampler = if (srcSampleRate != targetSampleRate) {
                                if (activeResampler?.srcRate == srcSampleRate && activeResampler.dstRate == targetSampleRate) {
                                    activeResampler
                                } else {
                                    SincStereoResampler(srcSampleRate, targetSampleRate)
                                }
                            } else {
                                null
                            }
                            madeProgress = true
                        }
                    }

                    if (madeProgress) {
                        noProgressCount = 0
                    } else {
                        noProgressCount++
                        if (noProgressCount >= MAX_STALL_ITERATIONS) {
                            throw IllegalStateException("Audio decoder timed out before producing audio")
                        }
                    }
                }
            } finally {
                runCatching { codec.stop() }
                runCatching { codec.release() }
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (e: Exception) {
            Log.e(TAG, "Stream decoding error: ${e.javaClass.simpleName}: ${e.message}")
            throw e
        } finally {
            runCatching { extractor.release() }
            runCatching { pfd?.close() }
        }
    }

    private fun openValidatedSource(
        context: Context,
        uri: Uri,
        extractor: MediaExtractor
    ): ParcelFileDescriptor? {
        if (uri.scheme == "file") {
            val path = uri.path ?: throw IllegalArgumentException("Invalid file URI")
            val file = File(path)
            if (!file.exists() || !file.isFile) {
                throw IllegalStateException("Audio file not found: ${file.name}")
            }
            if (file.length() <= 0L) {
                throw IllegalStateException("Audio file is empty: ${file.name}")
            }
            extractor.setDataSource(path)
            return null
        }

        val pfd = try {
            context.contentResolver.openFileDescriptor(uri, "r")
        } catch (se: SecurityException) {
            throw IllegalStateException("Permission denied to read audio file", se)
        } catch (e: Exception) {
            Log.w(TAG, "openFileDescriptor fallback to setDataSource(context, uri): ${e.message}")
            null
        }

        if (pfd != null) {
            val statSize = pfd.statSize
            if (statSize == 0L) {
                runCatching { pfd.close() }
                throw IllegalStateException("Audio file is empty")
            }
            extractor.setDataSource(pfd.fileDescriptor)
            return pfd
        }

        extractor.setDataSource(context, uri, null)
        return null
    }

    private fun estimateStereoFrames(size: Int, channels: Int, pcmEncoding: Int): Int {
        if (size <= 0 || channels <= 0) return 0
        val bytesPerSample = when (pcmEncoding) {
            AudioFormat.ENCODING_PCM_FLOAT, AudioFormat.ENCODING_PCM_32BIT -> 4
            AudioFormat.ENCODING_PCM_24BIT_PACKED -> 3
            AudioFormat.ENCODING_PCM_8BIT -> 1
            else -> 2
        }
        return size / (bytesPerSample * channels)
    }

    fun decodePcmBufferToStereoFloat(
        buffer: ByteBuffer,
        offset: Int,
        size: Int,
        channels: Int,
        pcmEncoding: Int
    ): FloatArray {
        val frames = estimateStereoFrames(size, channels, pcmEncoding)
        if (frames <= 0) return FloatArray(0)
        val out = FloatArray(frames * 2)
        val decoded = decodePcmBufferToStereoFloatInto(buffer, offset, size, channels, pcmEncoding, out)
        return if (decoded == frames) out else out.copyOf(decoded * 2)
    }

    /**
     * Zero-allocation in-place PCM -> normalized [-1..1] stereo float decoder.
     * Supports 8-bit unsigned, 16-bit signed, 24-bit packed, 32-bit int, and 32-bit IEEE float.
     */
    fun decodePcmBufferToStereoFloatInto(
        buffer: ByteBuffer,
        offset: Int,
        size: Int,
        channels: Int,
        pcmEncoding: Int,
        outStereo: FloatArray
    ): Int {
        if (size <= 0 || channels <= 0) return 0
        val slice = buffer.duplicate().order(ByteOrder.LITTLE_ENDIAN)
        slice.position(offset)
        slice.limit(offset + size)

        val maxFrames = outStereo.size / 2
        return when (pcmEncoding) {
            AudioFormat.ENCODING_PCM_FLOAT -> {
                val fb = slice.asFloatBuffer()
                val frames = min(maxFrames, fb.remaining() / channels)
                for (f in 0 until frames) {
                    val rawL = fb.get()
                    val l = if (rawL.isFinite()) rawL.coerceIn(-1f, 1f) else 0f
                    val rawR = if (channels == 1) l else fb.get()
                    val r = if (channels == 1) l else if (rawR.isFinite()) rawR.coerceIn(-1f, 1f) else 0f
                    for (c in 2 until channels) fb.get()
                    outStereo[f * 2] = l
                    outStereo[f * 2 + 1] = r
                }
                frames
            }
            AudioFormat.ENCODING_PCM_8BIT -> {
                val frames = min(maxFrames, slice.remaining() / channels)
                for (f in 0 until frames) {
                    val l = ((slice.get().toInt() and 0xFF) - 128) / 128f
                    val r = if (channels == 1) l else ((slice.get().toInt() and 0xFF) - 128) / 128f
                    for (c in 2 until channels) slice.get()
                    outStereo[f * 2] = l
                    outStereo[f * 2 + 1] = r
                }
                frames
            }
            AudioFormat.ENCODING_PCM_24BIT_PACKED -> {
                val frames = min(maxFrames, slice.remaining() / (3 * channels))
                fun readInt24(): Float {
                    val b0 = slice.get().toInt() and 0xFF
                    val b1 = slice.get().toInt() and 0xFF
                    val b2 = slice.get().toInt()
                    val raw = (b2 shl 16) or (b1 shl 8) or b0
                    return (raw / 8388608f).coerceIn(-1f, 1f)
                }
                for (f in 0 until frames) {
                    val l = readInt24()
                    val r = if (channels == 1) l else readInt24()
                    for (c in 2 until channels) readInt24()
                    outStereo[f * 2] = l
                    outStereo[f * 2 + 1] = r
                }
                frames
            }
            AudioFormat.ENCODING_PCM_32BIT -> {
                val ib = slice.asIntBuffer()
                val frames = min(maxFrames, ib.remaining() / channels)
                for (f in 0 until frames) {
                    val l = (ib.get() / 2147483648f).coerceIn(-1f, 1f)
                    val r = if (channels == 1) l else (ib.get() / 2147483648f).coerceIn(-1f, 1f)
                    for (c in 2 until channels) ib.get()
                    outStereo[f * 2] = l
                    outStereo[f * 2 + 1] = r
                }
                frames
            }
            else -> { // ENCODING_PCM_16BIT
                val sb = slice.asShortBuffer()
                val frames = min(maxFrames, sb.remaining() / channels)
                for (f in 0 until frames) {
                    val l = sb.get() / 32768f
                    val r = if (channels == 1) l else sb.get() / 32768f
                    for (c in 2 until channels) sb.get()
                    outStereo[f * 2] = l
                    outStereo[f * 2 + 1] = r
                }
                frames
            }
        }
    }

    /**
     * Generates a lightweight ~96-bar waveform envelope in the background via sparse MediaExtractor
     * seeking so waveform display never blocks playback or spikes RAM.
     */
    suspend fun extractFastWaveformPeaks(
        context: Context,
        uriString: String,
        targetBars: Int = 96
    ): FloatArray = withContext(Dispatchers.IO) {
        val uri = Uri.parse(uriString)
        val extractor = MediaExtractor()
        var pfd: ParcelFileDescriptor? = null
        val peaks = FloatArray(targetBars) { 0.12f }

        try {
            pfd = openValidatedSource(context, uri, extractor)
            var audioIdx = -1
            var format: MediaFormat? = null
            for (i in 0 until extractor.trackCount) {
                val fmt = extractor.getTrackFormat(i)
                val mime = fmt.getString(MediaFormat.KEY_MIME) ?: ""
                if (mime.startsWith("audio/")) {
                    audioIdx = i
                    format = fmt
                    break
                }
            }
            if (audioIdx < 0 || format == null) return@withContext peaks
            extractor.selectTrack(audioIdx)
            val mime = format.getString(MediaFormat.KEY_MIME) ?: return@withContext peaks
            val durationUs = if (format.containsKey(MediaFormat.KEY_DURATION)) {
                format.getLong(MediaFormat.KEY_DURATION)
            } else 0L
            if (durationUs <= 0L) return@withContext peaks

            var channels = if (format.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) {
                format.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceIn(1, 8)
            } else 2
            var pcmEnc = if (format.containsKey(MediaFormat.KEY_PCM_ENCODING)) {
                format.getInteger(MediaFormat.KEY_PCM_ENCODING)
            } else AudioFormat.ENCODING_PCM_16BIT

            val codec = MediaCodec.createDecoderByType(mime)
            codec.configure(format, null, null, 0)
            codec.start()

            val info = MediaCodec.BufferInfo()
            var scratch = FloatArray(8192)
            try {
                for (bar in 0 until targetBars) {
                    currentCoroutineContext().ensureActive()
                    val tUs = ((bar + 0.5) / targetBars.toDouble() * durationUs).toLong()
                    extractor.seekTo(tUs, MediaExtractor.SEEK_TO_CLOSEST_SYNC)
                    codec.flush()

                    var barPeak = 0f
                    var inputFramesFed = 0
                    var attempts = 0
                    while (attempts < 14) {
                        if (inputFramesFed < 2) {
                            val inIdx = codec.dequeueInputBuffer(4000)
                            if (inIdx >= 0) {
                                val inBuf = codec.getInputBuffer(inIdx)
                                val sz = if (inBuf != null) extractor.readSampleData(inBuf, 0) else -1
                                if (sz >= 0) {
                                    codec.queueInputBuffer(inIdx, 0, sz, extractor.sampleTime, 0)
                                    extractor.advance()
                                    inputFramesFed++
                                } else {
                                    codec.queueInputBuffer(inIdx, 0, 0, 0L, MediaCodec.BUFFER_FLAG_END_OF_STREAM)
                                    inputFramesFed = 2
                                }
                            }
                        }

                        val outIdx = codec.dequeueOutputBuffer(info, 4000)
                        if (outIdx >= 0) {
                            val outBuf = codec.getOutputBuffer(outIdx)
                            if (outBuf != null && info.size > 0) {
                                val framesNeeded = estimateStereoFrames(info.size, channels, pcmEnc)
                                if (scratch.size < framesNeeded * 2) {
                                    scratch = FloatArray(framesNeeded * 2)
                                }
                                val decoded = decodePcmBufferToStereoFloatInto(
                                    outBuf, info.offset, info.size, channels, pcmEnc, scratch
                                )
                                for (i in 0 until decoded * 2) {
                                    val a = abs(scratch[i])
                                    if (a > barPeak) barPeak = a
                                }
                            }
                            codec.releaseOutputBuffer(outIdx, false)
                            if (barPeak > 0.01f) break
                        } else if (outIdx == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                            val nf = codec.outputFormat
                            if (nf.containsKey(MediaFormat.KEY_CHANNEL_COUNT)) channels = nf.getInteger(MediaFormat.KEY_CHANNEL_COUNT).coerceIn(1, 8)
                            if (nf.containsKey(MediaFormat.KEY_PCM_ENCODING)) pcmEnc = nf.getInteger(MediaFormat.KEY_PCM_ENCODING)
                        }
                        attempts++
                    }
                    peaks[bar] = barPeak.coerceIn(0.06f, 1f)
                }
            } finally {
                runCatching { codec.stop() }
                runCatching { codec.release() }
            }
        } catch (ce: CancellationException) {
            throw ce
        } catch (e: Exception) {
            Log.w(TAG, "Sparse waveform extraction fallback used: ${e.message}")
        } finally {
            runCatching { extractor.release() }
            runCatching { pfd?.close() }
        }
        peaks
    }

    fun computeWaveformPeaks(pcmStereo: FloatArray, numFrames: Int, targetPeaks: Int = 96): FloatArray {
        if (numFrames <= 0 || targetPeaks <= 0) return FloatArray(0)
        val peaks = FloatArray(targetPeaks)
        val framesPerBin = max(1.0, numFrames.toDouble() / targetPeaks.toDouble())
        for (b in 0 until targetPeaks) {
            val start = (b * framesPerBin).toInt().coerceIn(0, numFrames - 1)
            val end = ((b + 1) * framesPerBin).toInt().coerceIn(start + 1, numFrames)
            val step = max(1, (end - start) / 64)
            var peak = 0f
            var idx = start
            while (idx < end) {
                val amp = max(abs(pcmStereo[idx * 2]), abs(pcmStereo[idx * 2 + 1]))
                if (amp > peak) peak = amp
                idx += step
            }
            peaks[b] = peak.coerceIn(0.05f, 1f)
        }
        return peaks
    }

    fun savePeaksToFile(file: File, peaks: FloatArray) {
        file.parentFile?.mkdirs()
        DataOutputStream(file.outputStream().buffered()).use { out ->
            out.writeInt(peaks.size)
            for (p in peaks) out.writeFloat(p)
        }
    }

    fun loadPeaksFromFile(file: File): FloatArray? {
        if (!file.exists()) return null
        return runCatching {
            DataInputStream(file.inputStream().buffered()).use { inp ->
                val count = inp.readInt().coerceIn(0, 10000)
                FloatArray(count) { inp.readFloat() }
            }
        }.onFailure { e ->
            Log.w(TAG, "Failed reading cached waveform peaks: ${e.message}")
        }.getOrNull()
    }
}
