package com.example

import android.media.AudioFormat
import com.example.musicspeed.core.util.FormatUtils
import com.example.musicspeed.data.local.entity.TrackEntity
import com.example.musicspeed.domain.model.AppThemeMode
import com.example.musicspeed.domain.model.AudioProcessingState
import com.example.musicspeed.domain.model.ReverbPreset
import com.example.musicspeed.domain.model.SortOrder
import com.example.musicspeed.feature.MainViewModel
import com.example.musicspeed.playback.AudioDecoder
import com.example.musicspeed.playback.SincStereoResampler
import org.junit.Assert.*
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.sin

class MusicSpeedUnitTest {

    @Test
    fun `pcm16 mono and stereo decoding produce normalized stereo floats`() {
        val monoBuf = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).apply {
            putShort(16384)
            putShort(-16384)
            flip()
        }
        val stereoFromMono = AudioDecoder.decodePcmBufferToStereoFloat(
            buffer = monoBuf,
            offset = 0,
            size = 4,
            channels = 1,
            pcmEncoding = AudioFormat.ENCODING_PCM_16BIT
        )
        assertEquals(4, stereoFromMono.size)
        assertEquals(0.5f, stereoFromMono[0], 0.001f)
        assertEquals(0.5f, stereoFromMono[1], 0.001f)
        assertEquals(-0.5f, stereoFromMono[2], 0.001f)
        assertEquals(-0.5f, stereoFromMono[3], 0.001f)

        val floatBuf = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN).apply {
            putFloat(0.25f)
            putFloat(-0.75f)
            flip()
        }
        val decodedFloat = AudioDecoder.decodePcmBufferToStereoFloat(
            buffer = floatBuf,
            offset = 0,
            size = 8,
            channels = 2,
            pcmEncoding = AudioFormat.ENCODING_PCM_FLOAT
        )
        assertEquals(2, decodedFloat.size)
        assertEquals(0.25f, decodedFloat[0], 0.0001f)
        assertEquals(-0.75f, decodedFloat[1], 0.0001f)

        val u8Buf = ByteBuffer.allocate(2).order(ByteOrder.LITTLE_ENDIAN).apply {
            put(192.toByte())
            put(64.toByte())
            flip()
        }
        val decoded8 = AudioDecoder.decodePcmBufferToStereoFloat(
            buffer = u8Buf,
            offset = 0,
            size = 2,
            channels = 2,
            pcmEncoding = AudioFormat.ENCODING_PCM_8BIT
        )
        assertEquals(0.5f, decoded8[0], 0.01f)
        assertEquals(-0.5f, decoded8[1], 0.01f)

        val empty = AudioDecoder.decodePcmBufferToStereoFloat(
            buffer = ByteBuffer.allocate(0),
            offset = 0,
            size = 0,
            channels = 2,
            pcmEncoding = AudioFormat.ENCODING_PCM_16BIT
        )
        assertEquals(0, empty.size)
    }

    @Test
    fun `lanczos windowed-sinc resampler preserves DC gain, stereo isolation, and chunk continuity`() {
        val resampler = SincStereoResampler(srcRate = 44100, dstRate = 48000)
        val scratch = FloatArray(4096 * 2)

        // 1. Steady DC + stereo isolation: Left = +0.5, Right = -0.35
        val dcFrames = 4410
        val dcIn = FloatArray(dcFrames * 2) { idx -> if (idx % 2 == 0) 0.5f else -0.35f }
        val dcOut = mutableListOf<Float>()
        resampler.processChunk(dcIn, dcFrames, { chunk, frames ->
            for (i in 0 until frames * 2) dcOut.add(chunk[i])
        }, scratch)
        resampler.flushRemaining({ chunk, frames ->
            for (i in 0 until frames * 2) dcOut.add(chunk[i])
        }, scratch)

        val outFrames = dcOut.size / 2
        assertTrue(outFrames in 4750..4850)
        // Check steady interior samples (after 16-tap warmup) preserve L=+0.5, R=-0.35 accurately
        for (f in 32 until outFrames - 32) {
            assertEquals(0.5f, dcOut[f * 2], 0.002f)
            assertEquals(-0.35f, dcOut[f * 2 + 1], 0.002f)
        }

        // 2. Multi-chunk continuity across irregular buffer boundaries (440Hz sine @ 44.1kHz -> 48kHz)
        resampler.reset()
        val sineFrames = 4410
        val sineIn = FloatArray(sineFrames * 2)
        for (i in 0 until sineFrames) {
            val s = (0.7 * sin(2.0 * Math.PI * 440.0 * i / 44100.0)).toFloat()
            sineIn[i * 2] = s
            sineIn[i * 2 + 1] = -s
        }
        val sineOut = mutableListOf<Float>()
        var offset = 0
        while (offset < sineFrames) {
            val chunkLen = minOf(113, sineFrames - offset)
            val slice = sineIn.copyOfRange(offset * 2, (offset + chunkLen) * 2)
            resampler.processChunk(slice, chunkLen, { chunk, frames ->
                for (i in 0 until frames * 2) sineOut.add(chunk[i])
            }, scratch)
            offset += chunkLen
        }
        val sineOutFrames = sineOut.size / 2
        assertTrue(sineOutFrames > 4600)
        // Verify smooth sample-to-sample derivative (max step for 440Hz @ 48kHz * 0.7 amp is ~0.041)
        var maxDelta = 0f
        for (f in 17 until sineOutFrames) {
            assertTrue(sineOut[f * 2].isFinite())
            val d = abs(sineOut[f * 2] - sineOut[(f - 1) * 2])
            if (d > maxDelta) maxDelta = d
            assertEquals(-sineOut[f * 2], sineOut[f * 2 + 1], 0.0005f)
        }
        assertTrue("Expected smooth sinc continuity (maxDelta=$maxDelta)", maxDelta < 0.06f)
    }

    @Test
    fun `waveform peak extraction and disk cache round-trip accurately`() {
        val frames = 4410
        val pcm = FloatArray(frames * 2)
        for (i in 0 until frames) {
            val s = (0.75 * sin(2.0 * Math.PI * 440.0 * i / 44100.0)).toFloat()
            pcm[i * 2] = s
            pcm[i * 2 + 1] = s
        }
        val peaks = AudioDecoder.computeWaveformPeaks(pcm, frames, 96)
        assertEquals(96, peaks.size)
        assertTrue(peaks.all { it in 0.05f..1f })
        assertTrue(peaks.maxOrNull()!! > 0.6f)

        val tempFile = File.createTempFile("peaks_test_", ".peaks")
        try {
            AudioDecoder.savePeaksToFile(tempFile, peaks)
            val loaded = AudioDecoder.loadPeaksFromFile(tempFile)
            assertNotNull(loaded)
            assertArrayEquals(peaks, loaded!!, 0.0001f)
        } finally {
            tempFile.delete()
        }
    }

    @Test
    fun `library sorting and search query filtering work across all 4 sort modes`() {
        val tracks = listOf(
            TrackEntity("1", "u1", "Zebra Song", "Artist A", "Alb", 1000, "MP3", 100, true, 10L, 100L),
            TrackEntity("2", "u2", "Alpha Tune", "<unknown artist>", "Alb", 2000, "WAV", 200, true, 20L, 300L),
            TrackEntity("3", "u3", "Middle Note", "Artist B", "Alb", 3000, "FLAC", 300, false, 30L, 200L)
        )

        assertEquals(
            listOf("Alpha Tune", "Middle Note", "Zebra Song"),
            MainViewModel.sortTracks(tracks, SortOrder.TITLE_ASC).map { it.title }
        )
        assertEquals(
            listOf("Zebra Song", "Middle Note", "Alpha Tune"),
            MainViewModel.sortTracks(tracks, SortOrder.TITLE_DESC).map { it.title }
        )
        assertEquals(
            listOf("Alpha Tune", "Middle Note", "Zebra Song"),
            MainViewModel.sortTracks(tracks, SortOrder.MODIFIED_NEWEST).map { it.title }
        )
        assertEquals(
            listOf("Zebra Song", "Middle Note", "Alpha Tune"),
            MainViewModel.sortTracks(tracks, SortOrder.MODIFIED_OLDEST).map { it.title }
        )

        assertEquals(1, MainViewModel.filterByQuery(tracks, "middle").size)
        assertEquals(3, MainViewModel.filterByQuery(tracks, "   ").size)
    }

    @Test
    fun `default audio processing state and presets stay valid`() {
        val defaults = AudioProcessingState()
        assertEquals(100f, defaults.tempoPercent, 0.001f)
        assertEquals(0f, defaults.pitchSemitones, 0.001f)
        assertFalse(defaults.reverbEnabled)
        assertEquals(ReverbPreset.STUDIO, defaults.reverbPreset)
        assertEquals("Pure Black", AppThemeMode.BLACK.displayName)
        assertEquals("Dark Blue", AppThemeMode.DARK_BLUE.displayName)

        for (preset in ReverbPreset.entries) {
            assertTrue(preset.roomSize in 0f..1f)
            assertTrue(preset.damping in 0f..1f)
            assertTrue(preset.mix in 0f..1f)
        }
    }

    @Test
    fun `format utils formats timecodes and file sizes`() {
        assertEquals("00:00", FormatUtils.formatTimeMs(0L))
        assertEquals("01:05", FormatUtils.formatTimeMs(65_000L))
        assertEquals("01:05.3", FormatUtils.formatTimePreciseMs(65_340L))
        assertEquals("2.0 MB", FormatUtils.formatFileSize(2L * 1024L * 1024L))
    }
}
