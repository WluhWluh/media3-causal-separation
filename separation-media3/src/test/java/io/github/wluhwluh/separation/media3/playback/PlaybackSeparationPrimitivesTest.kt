package io.github.wluhwluh.separation.media3.playback

import io.github.wluhwluh.separation.core.dsp.PcmFloatConverter
import io.github.wluhwluh.separation.core.model.BlockProcessMetrics
import io.github.wluhwluh.separation.core.model.PcmEncoding
import io.github.wluhwluh.separation.core.model.SeparationAudioFormat
import io.github.wluhwluh.separation.core.model.SourceSeparationMixCurve
import io.github.wluhwluh.separation.core.model.StemMixGains
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class PlaybackSeparationPrimitivesTest {

    // -------------------------------------------------------------------------
    // DryHistoryRingBuffer
    // -------------------------------------------------------------------------

    @Test
    fun dryHistoryRingPreservesHistoryTailAcrossWrapAround() {
        val format = SeparationAudioFormat(
            sampleRateHz = 44_100,
            channelCount = 2,
            encoding = PcmEncoding.PCM_16BIT,
        )
        val ring = DryHistoryRingBuffer()
        ring.configure(format = format, leadCapacityFrames = 16, historyFrames = 8)

        // Feed 3 full wrap-around cycles (40 frames) while advancing writeCursor to keep lead full.
        val totalFrames = 40
        val allFloats = FloatArray(totalFrames * 2) { idx ->
            val frame = idx / 2
            val ch = idx % 2
            ((frame + 1) * (if (ch == 0) 1 else -1)) / 64.0f
        }

        var cursor = 0
        while (cursor < totalFrames) {
            val chunk = minOf(6, totalFrames - cursor)
            val appended = ring.appendFloat(allFloats, sourceOffsetFrames = cursor, frameCount = chunk)
            assertEquals(chunk, appended)
            cursor += appended

            // Keep lead near capacity so history tail is stressed at the exact wrap boundary.
            if (ring.bufferedLeadFrames > 10) {
                ring.advanceWriteCursorBy(ring.bufferedLeadFrames - 10)
            }
        }

        // Fill lead right up to leadCapacityFrames (16): history [W - 8, W) must STILL be intact!
        val w = ring.writeCursorFrames
        val historyOut = FloatArray(8 * 2)
        val copiedHistory = ring.copyHistoryEndingAt(anchorFrame = w, dest = historyOut, maxFrames = 8)
        assertEquals(8, copiedHistory)

        val expectedStart = (w - 8L).toInt()
        for (i in 0 until 8 * 2) {
            assertEquals(allFloats[expectedStart * 2 + i], historyOut[i], 1e-6f)
        }

        // Verify unwritten lead [W, I) is also intact and round-trips to PCM_16BIT.
        val leadCount = ring.bufferedLeadFrames
        val pcmOut = ByteBuffer.allocate(leadCount * format.frameSizeBytes).order(ByteOrder.LITTLE_ENDIAN)
        assertTrue(ring.writeRangeToPcm(startFrame = w, frameCount = leadCount, dest = pcmOut))
        pcmOut.flip()

        val decoded = FloatArray(leadCount * 2)
        PcmFloatConverter.pcmToFloat(pcmOut, decoded, 0, leadCount, 2, PcmEncoding.PCM_16BIT)
        for (i in 0 until leadCount * 2) {
            assertEquals(allFloats[w.toInt() * 2 + i], decoded[i], 1.0f / 32_768.0f + 1e-6f)
        }
    }

    @Test
    fun dryHistoryRingAppendsPcm24AndSanitizesNonFiniteFloatInputs() {
        val pcm24Format = SeparationAudioFormat(48_000, 2, PcmEncoding.PCM_24BIT)
        val ring = DryHistoryRingBuffer()
        ring.configure(pcm24Format, leadCapacityFrames = 12, historyFrames = 4)

        val srcFloats = FloatArray(10 * 2) { i -> (i - 10) / 20.0f }
        val pcmBuf = ByteBuffer.allocate(10 * pcm24Format.frameSizeBytes)
        PcmFloatConverter.floatToPcm(srcFloats, 0, pcmBuf, 10, 2, PcmEncoding.PCM_24BIT)
        pcmBuf.flip()

        assertEquals(10, ring.appendFromPcm(pcmBuf))
        assertEquals(0, pcmBuf.remaining())

        val readBack = FloatArray(10 * 2)
        assertTrue(ring.copyRange(0L, 10, readBack))
        for (i in srcFloats.indices) {
            assertEquals(srcFloats[i], readBack[i], 1e-5f)
        }

        val floatFormat = SeparationAudioFormat(48_000, 2, PcmEncoding.PCM_FLOAT)
        ring.configure(floatFormat, leadCapacityFrames = 8, historyFrames = 4)
        val dirty = floatArrayOf(0.25f, Float.NaN, Float.POSITIVE_INFINITY, -0.5f)
        assertEquals(2, ring.appendFloat(dirty, frameCount = 2))
        val clean = FloatArray(4)
        assertTrue(ring.copyRange(0L, 2, clean))
        assertArrayEquals(floatArrayOf(0.25f, 0.0f, 0.0f, -0.5f), clean, 0.0f)
    }

    @Test
    fun dryHistoryRingReplayTailExpandsRetentionWithoutGrowingPrimeHistory() {
        val format = SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_16BIT)
        val ring = DryHistoryRingBuffer()
        ring.configure(format = format, leadCapacityFrames = 10, historyFrames = 4, replayTailFrames = 12)

        assertEquals(4, ring.historyFrames)
        assertEquals(22, ring.capacityFrames)

        val totalFrames = 50
        val allFloats = FloatArray(totalFrames * 2) { idx ->
            val frame = idx / 2
            val ch = idx % 2
            ((frame + 1) * (if (ch == 0) 1 else -1)) / 64.0f
        }
        var cursor = 0
        while (cursor < totalFrames) {
            val chunk = minOf(5, totalFrames - cursor)
            assertEquals(chunk, ring.appendFloat(allFloats, sourceOffsetFrames = cursor, frameCount = chunk))
            cursor += chunk
            if (ring.bufferedLeadFrames > 5) {
                ring.advanceWriteCursorBy(ring.bufferedLeadFrames - 5)
            }
        }

        val w = ring.writeCursorFrames
        // Prime history default must stay bounded by historyFrames (4), not replayTailFrames (12).
        val primeOut = FloatArray(12 * 2)
        assertEquals(4, ring.copyHistoryEndingAt(anchorFrame = w, dest = primeOut))

        // Full 12-frame replay tail before writeCursor must remain physically intact across wrap-arounds.
        assertTrue(ring.hasRetainedRange(w - 12L, w))
        assertFalse(ring.hasRetainedRange(w - 20L, w))

        val pcmOut = ByteBuffer.allocate(12 * format.frameSizeBytes).order(ByteOrder.LITTLE_ENDIAN)
        assertTrue(ring.writeRangeToPcm(startFrame = w - 12L, frameCount = 12, dest = pcmOut))
        pcmOut.flip()
        val decoded = FloatArray(12 * 2)
        PcmFloatConverter.pcmToFloat(pcmOut, decoded, 0, 12, 2, PcmEncoding.PCM_16BIT)
        val startIdx = (w - 12L).toInt() * 2
        for (i in decoded.indices) {
            assertEquals(allFloats[startIdx + i], decoded[i], 1.0f / 32_768.0f + 1e-6f)
        }
    }

    // -------------------------------------------------------------------------
    // WetStemRingBuffer
    // -------------------------------------------------------------------------

    @Test
    fun wetStemRingHandlesGenerationIsolationSkipAheadAndFullBackpressure() {
        val ring = WetStemRingBuffer()
        ring.configure(channelCount = 2, capacityFrames = 10, generation = 1L, startFrame = 100L)

        val vocalA = FloatArray(6 * 2) { i -> 0.1f * (i + 1) }
        val accompA = FloatArray(6 * 2) { i -> -0.05f * (i + 1) }
        assertEquals(WetStemRingBuffer.WriteStatus.WRITTEN, ring.writeStems(1L, vocalA, accompA, 6))
        assertEquals(106L, ring.wetReadyCursor(1L))
        assertEquals(-1L, ring.wetReadyCursor(2L))

        // Writing 5 more frames into 4 free slots must fail cleanly without overwriting unread data.
        assertEquals(
            WetStemRingBuffer.WriteStatus.BUFFER_FULL,
            ring.writeStems(1L, FloatArray(5 * 2), FloatArray(5 * 2), 5),
        )

        // Simulate PRIME_DRY -> RUN_WET skip-ahead: read starting at frame 102 (skipping 100..101).
        val outV = FloatArray(4 * 2)
        val outA = FloatArray(4 * 2)
        assertEquals(4, ring.readStems(generation = 1L, startFrame = 102L, maxFrames = 4, outVocal = outV, outAccomp = outA))
        for (i in 0 until 4 * 2) {
            assertEquals(vocalA[2 * 2 + i], outV[i], 0.0f)
            assertEquals(accompA[2 * 2 + i], outA[i], 0.0f)
        }

        // Now ring is empty at cursor 106; writing 8 frames wraps cleanly around capacity 10.
        val vocalB = FloatArray(8 * 2) { i -> 0.2f + i * 0.01f }
        val accompB = FloatArray(8 * 2) { i -> -0.2f - i * 0.01f }
        assertEquals(WetStemRingBuffer.WriteStatus.WRITTEN, ring.writeStems(1L, vocalB, accompB, 8))
        assertEquals(8, ring.availableFramesFrom(1L, 106L))

        val outV2 = FloatArray(8 * 2)
        val outA2 = FloatArray(8 * 2)
        assertEquals(8, ring.readStems(1L, 106L, 8, outV2, outA2))
        assertArrayEquals(vocalB, outV2, 0.0f)
        assertArrayEquals(accompB, outA2, 0.0f)

        // Switching generation rejects stale writes immediately.
        ring.resetForGeneration(newGeneration = 2L, startFrame = 0L)
        assertEquals(
            WetStemRingBuffer.WriteStatus.STALE_GENERATION,
            ring.writeStems(1L, vocalA, accompA, 6),
        )
        assertEquals(0L, ring.wetReadyCursor(2L))
    }

    @Test
    fun wetStemRingRetainedTailSurvivesWrapAroundAndReadWithoutAdvancing() {
        val ring = WetStemRingBuffer()
        ring.configure(
            channelCount = 2,
            capacityFrames = 6,
            generation = 1L,
            startFrame = 100L,
            retainedTailFrames = 4,
        )

        val vocalA = FloatArray(6 * 2) { i -> 0.10f + i * 0.01f }
        val accompA = FloatArray(6 * 2) { i -> -0.10f - i * 0.01f }
        assertEquals(WetStemRingBuffer.WriteStatus.WRITTEN, ring.writeStems(1L, vocalA, accompA, 6))

        val consumedV = FloatArray(6 * 2)
        val consumedA = FloatArray(6 * 2)
        assertEquals(6, ring.readStems(1L, 100L, 6, consumedV, consumedA))

        // Consumed tail [102, 106) is protected; writing 6 unread frames [106, 112) wraps cleanly.
        val vocalB = FloatArray(6 * 2) { i -> 0.50f + i * 0.01f }
        val accompB = FloatArray(6 * 2) { i -> -0.50f - i * 0.01f }
        assertEquals(WetStemRingBuffer.WriteStatus.WRITTEN, ring.writeStems(1L, vocalB, accompB, 6))

        // 4 retained + 6 unread = 10 total capacity -> 1 extra frame must hit BUFFER_FULL to protect tail.
        assertEquals(
            WetStemRingBuffer.WriteStatus.BUFFER_FULL,
            ring.writeStems(1L, FloatArray(2), FloatArray(2), 1),
        )

        assertTrue(ring.hasRetainedRange(1L, 102L, 106L))
        assertFalse(ring.hasRetainedRange(1L, 101L, 106L))
        assertFalse(ring.hasRetainedRange(2L, 102L, 106L))

        // Non-advancing read over retained tail [102, 106) recovers exact stems without moving readCursor.
        val tailV = FloatArray(4 * 2)
        val tailA = FloatArray(4 * 2)
        assertEquals(4, ring.readStems(1L, 102L, 4, tailV, tailA, advanceReadCursor = false))
        for (i in 0 until 4 * 2) {
            assertEquals(vocalA[2 * 2 + i], tailV[i], 0.0f)
            assertEquals(accompA[2 * 2 + i], tailA[i], 0.0f)
        }

        // Unread [106, 112) remains completely intact after non-advancing tail replay.
        val nextV = FloatArray(6 * 2)
        val nextA = FloatArray(6 * 2)
        assertEquals(6, ring.readStems(1L, 106L, 6, nextV, nextA))
        assertArrayEquals(vocalB, nextV, 0.0f)
        assertArrayEquals(accompB, nextA, 0.0f)
    }

    // -------------------------------------------------------------------------
    // StemGainRampMixer
    // -------------------------------------------------------------------------

    @Test
    fun stemGainRampMixerPreservesUnityAndSmoothlyRampsWithoutDrift() {
        val format = SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_FLOAT)
        val mixer = StemGainRampMixer(rampDurationMs = 5.0) // ~221 frames at 44.1 kHz
        mixer.configure(format, SourceSeparationMixCurve.UNITY_GAINS)

        val vocal = FloatArray(300 * 2) { 0.4f }
        val accomp = FloatArray(300 * 2) { 0.2f }
        val mixed = FloatArray(300 * 2)

        // Steady-state unity (1, 1) must match exact vocal + accomp.
        mixer.mixToFloat(vocal, accomp, frameCount = 10, destMixed = mixed)
        for (i in 0 until 20) {
            assertEquals(0.6f, mixed[i], 0.0f)
        }

        // Ramp from (1, 1) to pure vocal (1, 0): monotonic transition landing cleanly at 0.4f.
        mixer.setTargetGains(StemMixGains(vocalGain = 1.0f, accompGain = 0.0f))
        assertTrue(mixer.isRamping)

        // Repeated call with identical target must NOT restart an active ramp.
        mixer.mixToFloat(vocal, accomp, frameCount = 100, destMixed = mixed)
        assertTrue(mixer.isRamping)
        val midSample = mixed[99 * 2]
        assertTrue("mid-ramp sample $midSample should lie strictly inside (0.4, 0.6)", midSample > 0.41f && midSample < 0.59f)
        mixer.setTargetGains(StemMixGains(vocalGain = 1.0f, accompGain = 0.0f))

        mixer.mixToFloat(vocal, accomp, frameCount = 200, destMixed = mixed)
        assertFalse(mixer.isRamping)
        assertEquals(StemMixGains(1.0f, 0.0f), mixer.currentGains)
        assertEquals(0.4f, mixed[199 * 2], 1e-6f)

        // Snap applies immediately on frame 0 and encodes cleanly to PCM_16BIT.
        val pcm16Format = SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_16BIT)
        mixer.configure(pcm16Format, StemMixGains(0.0f, 1.0f))
        val pcmOut = ByteBuffer.allocate(4 * pcm16Format.frameSizeBytes).order(ByteOrder.LITTLE_ENDIAN)
        mixer.mixToPcm(vocal, accomp, frameCount = 4, destPcm = pcmOut)
        pcmOut.flip()
        val decoded = FloatArray(4 * 2)
        PcmFloatConverter.pcmToFloat(pcmOut, decoded, 0, 4, 2, PcmEncoding.PCM_16BIT)
        for (sample in decoded) {
            assertEquals(0.2f, sample, 1.0f / 32_768.0f + 1e-6f)
        }
    }

    @Test
    fun stemGainRampMixerSteadyFusedPcm16AndFloatMatchReferenceBitForBitAndPreserveOrder() {
        val gains = StemMixGains(vocalGain = 0.75f, accompGain = 0.4f)
        val v = floatArrayOf(
            0.1f, -0.2f, // skipped frame 0 (srcOffsetFrames = 1)
            0.6f, -0.8f,
            1.5f, -1.6f, // hard-clip range
            Float.NaN, Float.POSITIVE_INFINITY, // non-finite sanitization
            -0.333f, 0.25f,
        )
        val a = floatArrayOf(
            0.0f, 0.0f,
            0.5f, -0.5f,
            1.2f, -1.2f,
            0.2f, -0.2f,
            0.125f, -0.5f,
        )

        for (enc in listOf(PcmEncoding.PCM_16BIT, PcmEncoding.PCM_FLOAT)) {
            val fmt = SeparationAudioFormat(44_100, 2, enc)
            val fusedMixer = StemGainRampMixer()
            fusedMixer.configure(fmt, gains)
            assertFalse(fusedMixer.isRamping)

            val refMixer = StemGainRampMixer()
            refMixer.configure(fmt, gains)
            val refFloats = FloatArray(4 * 2)
            refMixer.mixToFloat(v, a, frameCount = 4, destMixed = refFloats, srcOffsetFrames = 1)
            val refBuf = ByteBuffer.allocate(8 + 4 * fmt.frameSizeBytes).order(ByteOrder.BIG_ENDIAN)
            refBuf.position(8)
            PcmFloatConverter.floatToPcm(refFloats, 0, refBuf, frameCount = 4, channelCount = 2, encoding = enc)

            val fusedBuf = ByteBuffer.allocate(8 + 4 * fmt.frameSizeBytes).order(ByteOrder.BIG_ENDIAN)
            fusedBuf.position(8)
            fusedMixer.mixToPcm(v, a, frameCount = 4, destPcm = fusedBuf, srcOffsetFrames = 1)

            assertEquals("Caller ByteOrder must be preserved for $enc", ByteOrder.BIG_ENDIAN, fusedBuf.order())
            assertEquals("Position must match reference for $enc", refBuf.position(), fusedBuf.position())
            assertArrayEquals("Fused steady-state $enc bytes diverged from reference", refBuf.array(), fusedBuf.array())
        }
    }

    // -------------------------------------------------------------------------
    // DownstreamLatencyCalibrator
    // -------------------------------------------------------------------------

    @Test
    fun calibratorLocksMultiPointUpperEnvelopeAndHandlesSpeedAndRouteChanges() {
        val cal = DownstreamLatencyCalibrator()
        val innerBufUs = 500_000L
        val firstPtsUs = 1_000_000L

        // Before advancing: never throttle and never cap AudioTrack buffer size.
        assertFalse(cal.shouldThrottle(1_800_000L, firstPtsUs, firstPtsUs, 1.0f, isPlaying = true))
        assertEquals(innerBufUs, cal.effectiveAudioTrackBufferSizeUs(innerBufUs, isSteadyThrottledPhase = true, isTransitionPhase = false))
        assertEquals(20_000L, cal.effectiveAudioTrackBufferSizeUs(innerBufUs, isSteadyThrottledPhase = false, isTransitionPhase = true))

        // Early sample (< firstPtsUs + 100 ms) must be ignored.
        assertFalse(
            cal.onInnerBufferFull(
                lastWrittenEndPtsUs = firstPtsUs + 750_000L,
                firstWrittenPtsUs = firstPtsUs,
                innerPosUs = firstPtsUs + 200_000L,
                innerBufferSizeUs = innerBufUs,
                playbackSpeed = 1.0f,
                isPlaying = true,
                nowWallUs = 100_000L,
            ),
        )
        assertTrue(cal.hasStartedAdvancing)
        assertEquals(40_000L, cal.effectiveAudioTrackBufferSizeUs(innerBufUs, isSteadyThrottledPhase = true, isTransitionPhase = false))

        // Simulate high-jitter Bluetooth LDAC sawtooth: 212, 265, 293, 240 ms across 300 ms span.
        val samplesUs = longArrayOf(212_000L, 265_000L, 293_000L, 240_000L)
        val wallTimesUs = longArrayOf(1_000_000L, 1_200_000L, 1_400_000L, 1_650_000L)
        for (i in samplesUs.indices) {
            val posUs = firstPtsUs + 500_000L + i * 200_000L
            val locked = cal.onInnerBufferFull(
                lastWrittenEndPtsUs = posUs + innerBufUs + samplesUs[i],
                firstWrittenPtsUs = firstPtsUs,
                innerPosUs = posUs,
                innerBufferSizeUs = innerBufUs,
                playbackSpeed = 1.0f,
                isPlaying = true,
                nowWallUs = wallTimesUs[i],
            )
            assertEquals(i == samplesUs.lastIndex, locked)
        }

        assertTrue(cal.isCalibrated)
        assertEquals(293_000L, cal.calibratedDownstreamWallUs)

        // At 1.0x: threshold = 293 + 150 = 443 ms.
        assertFalse(cal.shouldThrottle(2_000_000L + 440_000L, firstPtsUs, 2_000_000L, 1.0f, isPlaying = true))
        assertTrue(cal.shouldThrottle(2_000_000L + 445_000L, firstPtsUs, 2_000_000L, 1.0f, isPlaying = true))

        // At 1.5x: media diff 666 ms -> wall diff 444 ms >= 443 ms (throttle); 660 ms -> 440 ms (allow).
        assertFalse(cal.shouldThrottle(2_000_000L + 660_000L, firstPtsUs, 2_000_000L, 1.5f, isPlaying = true))
        assertTrue(cal.shouldThrottle(2_000_000L + 666_000L, firstPtsUs, 2_000_000L, 1.5f, isPlaying = true))

        // Route switch (e.g., BT -> wired headphone 30 ms) ignores stale BT samples during the
        // 350 ms settle window and then locks cleanly at 30 ms without carrying the old floor.
        cal.onAudioRouteChanged()
        assertFalse(cal.isCalibrated)
        assertTrue(cal.isCalibrationArmed)
        assertFalse(
            cal.onInnerBufferFull(
                lastWrittenEndPtsUs = firstPtsUs + 1_000_000L + innerBufUs + 293_000L,
                firstWrittenPtsUs = firstPtsUs,
                innerPosUs = firstPtsUs + 1_000_000L,
                innerBufferSizeUs = innerBufUs,
                playbackSpeed = 1.0f,
                isPlaying = true,
                nowWallUs = 2_000_000L,
            ),
        )
        assertFalse(
            cal.onInnerBufferFull(
                lastWrittenEndPtsUs = firstPtsUs + 1_200_000L + innerBufUs + 293_000L,
                firstWrittenPtsUs = firstPtsUs,
                innerPosUs = firstPtsUs + 1_200_000L,
                innerBufferSizeUs = innerBufUs,
                playbackSpeed = 1.0f,
                isPlaying = true,
                nowWallUs = 2_200_000L,
            ),
        )
        for (i in 0 until 4) {
            val posUs = firstPtsUs + 1_400_000L + i * 200_000L
            cal.onInnerBufferFull(
                lastWrittenEndPtsUs = posUs + innerBufUs + 30_000L,
                firstWrittenPtsUs = firstPtsUs,
                innerPosUs = posUs,
                innerBufferSizeUs = innerBufUs,
                playbackSpeed = 1.0f,
                isPlaying = true,
                nowWallUs = 2_400_000L + i * 200_000L,
            )
        }
        assertTrue(cal.isCalibrated)
        assertEquals(30_000L, cal.calibratedDownstreamWallUs)
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, cal.throttleTier)
    }

    @Test
    fun calibratorClampsAt600MsSelfHealsOnUnderrunAndStepRelaxes() {
        val cal = DownstreamLatencyCalibrator()
        val innerBufUs = 500_000L
        val firstPtsUs = 0L

        // Extreme latency 900 ms must clamp at 600 ms.
        for (i in 0 until 4) {
            cal.onInnerBufferFull(
                lastWrittenEndPtsUs = 500_000L + innerBufUs + 900_000L,
                firstWrittenPtsUs = firstPtsUs,
                innerPosUs = 500_000L,
                innerBufferSizeUs = innerBufUs,
                playbackSpeed = 1.0f,
                isPlaying = true,
                nowWallUs = i * 200_000L,
            )
        }
        assertEquals(600_000L, cal.calibratedDownstreamWallUs)

        // Reset session to simulate an early low speaker lock (110 ms) followed by an underrun.
        cal.resetSession()
        for (i in 0 until 4) {
            cal.onInnerBufferFull(
                lastWrittenEndPtsUs = 500_000L + innerBufUs + 110_000L,
                firstWrittenPtsUs = firstPtsUs,
                innerPosUs = 500_000L,
                innerBufferSizeUs = innerBufUs,
                playbackSpeed = 1.0f,
                isPlaying = true,
                nowWallUs = i * 200_000L,
            )
        }
        assertEquals(110_000L, cal.calibratedDownstreamWallUs)

        // Underrun #1: bumps +80 ms -> 190 ms floor, stays NORMAL_150MS, re-arms calibration.
        cal.onUnderrun()
        assertEquals(190_000L, cal.calibratedDownstreamWallUs)
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, cal.throttleTier)
        assertTrue(cal.isCalibrationArmed)

        // Even if next samples read 150 ms, floor keeps calibrated value >= 190 ms.
        for (i in 0 until 4) {
            cal.onInnerBufferFull(
                lastWrittenEndPtsUs = 800_000L + innerBufUs + 150_000L,
                firstWrittenPtsUs = firstPtsUs,
                innerPosUs = 800_000L,
                innerBufferSizeUs = innerBufUs,
                playbackSpeed = 1.0f,
                isPlaying = true,
                nowWallUs = 2_000_000L + i * 200_000L,
            )
        }
        assertEquals(190_000L, cal.calibratedDownstreamWallUs)

        // Underrun #2: bumps to 270 ms and relaxes tier to RELAXED_250MS.
        cal.onUnderrun()
        assertEquals(270_000L, cal.calibratedDownstreamWallUs)
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.RELAXED_250MS, cal.throttleTier)

        // Underrun #3: disables throttling completely (UNTHROTTLED) and stops capping buffer size.
        cal.onUnderrun()
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, cal.throttleTier)
        assertNull(cal.currentTargetInnerQueueWallUs())
        assertEquals(innerBufUs, cal.effectiveAudioTrackBufferSizeUs(innerBufUs, isSteadyThrottledPhase = true, isTransitionPhase = false))
    }

    @Test
    fun calibratorRelaxesWhenEstimatedHeadroomDropsBelow30Ms() {
        val cal = DownstreamLatencyCalibrator()
        val innerBufUs = 500_000L
        val firstPtsUs = 0L

        for (i in 0 until 4) {
            cal.onInnerBufferFull(
                lastWrittenEndPtsUs = 500_000L + innerBufUs + 100_000L,
                firstWrittenPtsUs = firstPtsUs,
                innerPosUs = 500_000L,
                innerBufferSizeUs = innerBufUs,
                playbackSpeed = 1.0f,
                isPlaying = true,
                nowWallUs = i * 200_000L,
            )
        }
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, cal.throttleTier)

        // Single and burst readings inside the 100 ms sample spacing allow writes without escalating.
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_000_000L))
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_020_000L))
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_080_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, cal.throttleTier)

        // A second spaced low-headroom reading still waits for confirmation, and a healthy reading resets the streak.
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_100_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, cal.throttleTier)
        assertTrue(cal.shouldThrottle(1_000_000L + 300_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_150_000L))
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_300_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, cal.throttleTier)

        // Three consecutive spaced low-headroom readings escalate NORMAL_150MS -> RELAXED_250MS.
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_400_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, cal.throttleTier)
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_500_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.RELAXED_250MS, cal.throttleTier)

        // Next escalation requires three fresh spaced readings; UNTHROTTLED clears calibration flags.
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_600_000L))
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_700_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.RELAXED_250MS, cal.throttleTier)
        assertFalse(cal.shouldThrottle(1_000_000L + 120_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 1_800_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, cal.throttleTier)
        assertFalse(cal.isCalibrated)
        assertFalse(cal.isCalibrationArmed)
    }

    @Test
    fun calibratorResetsTierOnFormatChangeAndRecoversWithBackoff() {
        val cal = DownstreamLatencyCalibrator()
        val innerBufUs = 500_000L
        val firstPtsUs = 0L

        fun lockAt(startWallUs: Long) {
            for (i in 0 until 4) {
                cal.onInnerBufferFull(
                    lastWrittenEndPtsUs = 500_000L + innerBufUs + 100_000L,
                    firstWrittenPtsUs = firstPtsUs,
                    innerPosUs = 500_000L,
                    innerBufferSizeUs = innerBufUs,
                    playbackSpeed = 1.0f,
                    isPlaying = true,
                    nowWallUs = startWallUs + i * 200_000L,
                )
            }
            assertTrue(cal.isCalibrated)
        }

        lockAt(0L)
        repeat(3) { cal.onUnderrun() }
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, cal.throttleTier)
        assertEquals(3, cal.underrunCount)

        // Same-format stream reset keeps the tier and underrun count.
        cal.onStreamReset()
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, cal.throttleTier)
        assertEquals(3, cal.underrunCount)

        // Pause does not count toward recovery; 30 s of advancing playback steps UNTHROTTLED -> RELAXED_250MS.
        assertFalse(cal.shouldThrottle(1_500_000L, firstPtsUs, 500_000L, 1.0f, isPlaying = true, nowWallUs = 10_000_000L))
        assertFalse(cal.shouldThrottle(1_500_000L, firstPtsUs, 500_000L, 1.0f, isPlaying = false, nowWallUs = 35_000_000L))
        assertFalse(cal.shouldThrottle(1_500_000L, firstPtsUs, 500_000L, 1.0f, isPlaying = true, nowWallUs = 40_000_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, cal.throttleTier)
        assertFalse(cal.shouldThrottle(1_500_000L, firstPtsUs, 500_000L, 1.0f, isPlaying = true, nowWallUs = 70_000_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.RELAXED_250MS, cal.throttleTier)
        assertTrue("Leaving UNTHROTTLED must re-arm calibration", cal.isCalibrationArmed)

        // Escalating again after a recovery doubles the next recovery window (30 s -> 60 s).
        cal.onUnderrun()
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, cal.throttleTier)
        assertFalse(cal.shouldThrottle(1_500_000L, firstPtsUs, 500_000L, 1.0f, isPlaying = true, nowWallUs = 80_000_000L))
        assertFalse(cal.shouldThrottle(1_500_000L, firstPtsUs, 500_000L, 1.0f, isPlaying = true, nowWallUs = 110_000_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, cal.throttleTier)
        assertFalse(cal.shouldThrottle(1_500_000L, firstPtsUs, 500_000L, 1.0f, isPlaying = true, nowWallUs = 140_000_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.RELAXED_250MS, cal.throttleTier)

        // Re-lock and confirm another clean 60 s steps RELAXED_250MS -> NORMAL_150MS.
        lockAt(141_000_000L)
        assertTrue(cal.shouldThrottle(1_000_000L + 400_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 142_000_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.RELAXED_250MS, cal.throttleTier)
        assertTrue(cal.shouldThrottle(1_000_000L + 400_000L, firstPtsUs, 1_000_000L, 1.0f, isPlaying = true, nowWallUs = 202_000_000L))
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, cal.throttleTier)

        // Format change (e.g. 5.1 -> stereo) clears tier, underrun count, and recovery backoff.
        repeat(3) { cal.onUnderrun() }
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.UNTHROTTLED, cal.throttleTier)
        cal.onFormatChanged()
        assertEquals(DownstreamLatencyCalibrator.ThrottleTier.NORMAL_150MS, cal.throttleTier)
        assertEquals(0, cal.underrunCount)
        assertTrue(cal.isCalibrationArmed)
        assertFalse(cal.isCalibrated)
    }

    // -------------------------------------------------------------------------
    // SeparationOverloadTracker
    // -------------------------------------------------------------------------

    @Test
    fun overloadTrackerAdjustsBudgetForSpeedUpAvoidsDoubleCountingAndHonorsWarmup() {
        val tracker = SeparationOverloadTracker(warmupBlocks = 0)
        assertEquals(92.88, SeparationOverloadTracker.effectiveBlockBudgetMs(1.0f), 0.01)
        assertEquals(92.88, SeparationOverloadTracker.effectiveBlockBudgetMs(0.5f), 0.01)
        assertEquals(61.92, SeparationOverloadTracker.effectiveBlockBudgetMs(1.5f), 0.01)
        assertEquals(46.44, SeparationOverloadTracker.effectiveBlockBudgetMs(2.0f), 0.01)

        // 70 ms is healthy at 1.0x, but over budget at 1.5x (61.92 ms).
        val slowMetrics = BlockProcessMetrics(elapsedMs = 70.0, budgetMs = 92.88, rtf = 0.75, pairCount = 1, nonFiniteRecovered = false)
        repeat(4) {
            assertFalse(tracker.recordBlock(slowMetrics, playbackSpeed = 1.5f))
        }
        assertEquals(4, tracker.consecutiveOverloadCount)

        // A single healthy block resets the slow-block streak.
        val healthyMetrics = BlockProcessMetrics(elapsedMs = 30.0, budgetMs = 92.88, rtf = 0.32, pairCount = 1, nonFiniteRecovered = false)
        assertFalse(tracker.recordBlock(healthyMetrics, playbackSpeed = 1.5f))
        assertEquals(0, tracker.consecutiveOverloadCount)

        // Slow blocks and wet underruns are tracked independently (max, not sum) so one slow block is never double-counted.
        repeat(3) { assertFalse(tracker.recordBlock(slowMetrics, playbackSpeed = 1.5f)) }
        repeat(3) { assertFalse(tracker.recordWetUnderrun(playbackSpeed = 1.5f)) }
        assertEquals(3, tracker.consecutiveOverloadCount)
        assertFalse(tracker.recordWetUnderrun(playbackSpeed = 1.5f))
        assertTrue(tracker.recordWetUnderrun(playbackSpeed = 1.5f))
        assertEquals(5, tracker.consecutiveOverloadCount)
        assertFalse(tracker.recordBlock(healthyMetrics, playbackSpeed = 1.5f))

        // Default warmup ignores initial cold-start blocks before counting the 5-block streak.
        val warmedTracker = SeparationOverloadTracker()
        assertFalse(warmedTracker.isWarmupComplete)
        repeat(SeparationOverloadTracker.DEFAULT_WARMUP_BLOCKS) {
            assertFalse(warmedTracker.recordBlock(slowMetrics, playbackSpeed = 1.5f))
            assertEquals(0, warmedTracker.consecutiveOverloadCount)
        }
        assertTrue(warmedTracker.isWarmupComplete)
        repeat(4) { assertFalse(warmedTracker.recordBlock(slowMetrics, playbackSpeed = 1.5f)) }
        assertTrue(warmedTracker.recordBlock(slowMetrics, playbackSpeed = 1.5f))
    }

    @Test
    fun overloadTrackerComputesSmoothedPerformanceLoadAndResetsCleanly() {
        val tracker = SeparationOverloadTracker()
        assertNull(tracker.smoothedLoadPercent)

        val budget1x = SeparationOverloadTracker.effectiveBlockBudgetMs(1.0f)

        // First block initializes EMA directly without cold-start ramp lag (25%).
        tracker.recordBlock(
            BlockProcessMetrics(elapsedMs = budget1x * 0.25, budgetMs = budget1x, rtf = 0.25, pairCount = 1, nonFiniteRecovered = false),
            playbackSpeed = 1.0f,
        )
        assertEquals(25, tracker.smoothedLoadPercent)

        // Second block at 60% blends with alpha=0.25 -> 0.25*60 + 0.75*25 = 33.75 -> 34%.
        tracker.recordBlock(
            BlockProcessMetrics(elapsedMs = budget1x * 0.60, budgetMs = budget1x, rtf = 0.60, pairCount = 1, nonFiniteRecovered = false),
            playbackSpeed = 1.0f,
        )
        assertEquals(34, tracker.smoothedLoadPercent)

        // Speeding up to 1.5x shrinks budget to 61.92 ms; 0.50*budget1x becomes 75% instant load -> 44%.
        tracker.recordBlock(
            BlockProcessMetrics(elapsedMs = budget1x * 0.50, budgetMs = budget1x, rtf = 0.50, pairCount = 1, nonFiniteRecovered = false),
            playbackSpeed = 1.5f,
        )
        assertEquals(44, tracker.smoothedLoadPercent)

        // Non-finite elapsed time must be ignored without poisoning the EMA.
        tracker.recordBlock(
            BlockProcessMetrics(elapsedMs = Double.NaN, budgetMs = budget1x, rtf = 0.0, pairCount = 1, nonFiniteRecovered = false),
            playbackSpeed = 1.0f,
        )
        assertEquals(44, tracker.smoothedLoadPercent)

        // Reset clears EMA so the next measurement starts cleanly with no prior bias.
        tracker.reset()
        assertNull(tracker.smoothedLoadPercent)

        // Over-budget blocks can exceed 100% honestly.
        tracker.recordBlock(
            BlockProcessMetrics(elapsedMs = budget1x * 1.25, budgetMs = budget1x, rtf = 1.25, pairCount = 1, nonFiniteRecovered = false),
            playbackSpeed = 1.0f,
        )
        assertEquals(125, tracker.smoothedLoadPercent)
    }

    @Test
    fun overloadTrackerClearsStreaksOnSuppressionExitWhileKeepingWarmupAndLoad() {
        var suppressed = false
        val tracker = SeparationOverloadTracker(
            warmupBlocks = 2,
            isOverloadSuppressed = { suppressed },
        )
        val budget = SeparationOverloadTracker.effectiveBlockBudgetMs(1.0f)
        val fast = BlockProcessMetrics(elapsedMs = 20.0, budgetMs = budget, rtf = 0.2, pairCount = 1, nonFiniteRecovered = false)
        val slow = BlockProcessMetrics(elapsedMs = 150.0, budgetMs = budget, rtf = 1.6, pairCount = 1, nonFiniteRecovered = false)

        repeat(2) { assertFalse(tracker.recordBlock(fast)) }
        assertTrue(tracker.isWarmupComplete)

        // Accumulate partial streaks (4 < 5) while overlap/grace suppression is active.
        suppressed = true
        repeat(4) { assertFalse(tracker.recordBlock(slow)) }
        repeat(4) { assertFalse(tracker.recordWetUnderrun()) }
        assertEquals(4, tracker.consecutiveOverloadCount)
        assertTrue((tracker.smoothedLoadPercent ?: 0) > 0)

        // Leaving suppression must discard prior streaks so a full fresh K=5 run is required,
        // without resetting warmup completion or smoothed load telemetry.
        suppressed = false
        assertFalse(tracker.recordBlock(slow))
        assertEquals(1, tracker.consecutiveOverloadCount)
        assertTrue(tracker.isWarmupComplete)
        assertTrue((tracker.smoothedLoadPercent ?: 0) > 0)

        repeat(3) { assertFalse(tracker.recordBlock(slow)) }
        assertTrue(tracker.recordBlock(slow))
        assertEquals(5, tracker.consecutiveOverloadCount)

        tracker.clearOverloadStreaks()
        assertEquals(0, tracker.consecutiveOverloadCount)
        assertTrue(tracker.isWarmupComplete)
        assertTrue((tracker.smoothedLoadPercent ?: 0) > 0)
    }

    // -------------------------------------------------------------------------
    // OpusHeadParser
    // -------------------------------------------------------------------------

    @Test
    fun opusHeadParserDetectsAmbisonicsFamiliesAndRejectsMalformedHeaders() {
        fun makeOpusHead(mappingFamily: Int): ByteArray {
            val header = ByteArray(19)
            "OpusHead".toByteArray(Charsets.US_ASCII).copyInto(header)
            header[8] = 1 // version
            header[9] = 4 // channels
            header[18] = mappingFamily.toByte()
            return header
        }

        assertEquals(0, OpusHeadParser.parseChannelMappingFamily(makeOpusHead(0)))
        assertFalse(OpusHeadParser.isOpusAmbisonics("audio/opus", listOf(makeOpusHead(0))))
        assertFalse(OpusHeadParser.isOpusAmbisonics("audio/opus", listOf(makeOpusHead(1))))
        assertTrue(OpusHeadParser.isOpusAmbisonics("audio/opus", listOf(makeOpusHead(2))))
        assertTrue(OpusHeadParser.isOpusAmbisonics("audio/opus", listOf(makeOpusHead(3))))
        assertFalse(OpusHeadParser.isOpusAmbisonics("audio/opus", listOf(makeOpusHead(255))))

        // Non-Opus MIME, truncated payload, wrong magic, or empty initData must not trigger bypass.
        assertFalse(OpusHeadParser.isOpusAmbisonics("audio/vorbis", listOf(makeOpusHead(2))))
        assertNull(OpusHeadParser.parseChannelMappingFamily(ByteArray(18)))
        assertNull(OpusHeadParser.parseChannelMappingFamily("NotOpusHead123456789".toByteArray(Charsets.US_ASCII)))
        assertFalse(OpusHeadParser.isOpusAmbisonics("audio/opus", emptyList()))
        assertFalse(OpusHeadParser.isOpusAmbisonics("audio/opus", null))
    }

    @Test
    fun calibratorAbsorbsContinuousAutoMixMicroStepsAndRecalibratesAtUnityOrLargeDrift() {
        val cal = DownstreamLatencyCalibrator()
        var nowWallUs = 1_000_000L
        cal.onPlaybackSpeedChanged(previousSpeed = 1.0f, newSpeed = 1.04f)
        cal.onInnerBufferFull(
            lastWrittenEndPtsUs = 1_200_000L,
            firstWrittenPtsUs = 0L,
            innerPosUs = 600_000L,
            innerBufferSizeUs = 250_000L,
            playbackSpeed = 1.04f,
            isPlaying = true,
            nowWallUs = nowWallUs,
        )
        nowWallUs += 400_000L
        repeat(4) { step ->
            cal.onInnerBufferFull(
                lastWrittenEndPtsUs = 1_200_000L + step * 250_000L,
                firstWrittenPtsUs = 0L,
                innerPosUs = 600_000L + step * 250_000L,
                innerBufferSizeUs = 250_000L,
                playbackSpeed = 1.04f,
                isPlaying = true,
                nowWallUs = nowWallUs + step * 250_000L,
            )
        }
        assertTrue("Calibrator should lock at 1.04x", cal.isCalibrated)

        // Simulate 16 ms AutoMix ramp from 1.040x -> 1.002x in 0.002x micro-steps: must NOT reset calibration.
        var prev = 1.04f
        var s = 1.038f
        while (s >= 1.002f) {
            assertFalse("Micro-step $prev -> $s must not reset calibration", cal.onPlaybackSpeedChanged(prev, s))
            assertTrue("Calibration must remain locked across micro-step $s", cal.isCalibrated)
            prev = s
            s -= 0.002f
        }

        // Crossing back to 1.0x (Sonic bypass boundary) triggers a single clean recalibration.
        assertTrue(cal.onPlaybackSpeedChanged(prev, 1.0f))
        assertFalse(cal.isCalibrated)
        assertTrue(cal.isCalibrationArmed)

        // Re-lock at 1.0x, then jump by >= 5% (1.0x -> 1.5x) and verify recalibration triggers.
        nowWallUs += 2_000_000L
        cal.onInnerBufferFull(2_000_000L, 0L, 1_400_000L, 250_000L, 1.0f, true, nowWallUs)
        nowWallUs += 400_000L
        repeat(4) { step ->
            cal.onInnerBufferFull(
                2_000_000L + step * 250_000L,
                0L,
                1_400_000L + step * 250_000L,
                250_000L,
                1.0f,
                true,
                nowWallUs + step * 250_000L,
            )
        }
        assertTrue(cal.isCalibrated)
        assertTrue(cal.onPlaybackSpeedChanged(1.0f, 1.5f))
        assertFalse(cal.isCalibrated)
    }

    @Test
    fun wetStemRingBufferFreeFramesRespectsRetainedTail() {
        val ring = WetStemRingBuffer()
        ring.configure(
            channelCount = 2,
            capacityFrames = 100,
            generation = 1L,
            startFrame = 0L,
            retainedTailFrames = 40,
        )
        assertEquals(100, ring.unreadCapacityFrames())
        assertEquals(140, ring.freeFrames(1L))
        assertEquals(0, ring.freeFrames(99L))

        val vocal = FloatArray(60 * 2) { 0.25f }
        val accomp = FloatArray(60 * 2) { 0.75f }
        assertEquals(WetStemRingBuffer.WriteStatus.WRITTEN, ring.writeStems(1L, vocal, accomp, 60))
        assertEquals(80, ring.freeFrames(1L))

        // Reading 50 frames retains 40 behind readCursor (oldestProtected = 10), so occupied = 60 - 10 = 50, free = 90.
        val outV = FloatArray(50 * 2)
        val outA = FloatArray(50 * 2)
        assertEquals(50, ring.readStems(1L, 0L, 50, outV, outA, advanceReadCursor = true))
        assertEquals(90, ring.freeFrames(1L))
    }

    @Test
    fun hiddenSeekPrerollControllerAdaptsOffsetPerTrackAndManagesTokens() {
        val controller = HiddenSeekPrerollController()

        assertNull("Targets inside the model pre-roll window must not arm", controller.arm(313L, "trackA"))
        assertFalse(controller.isDisplayActive())

        val first = controller.arm(10_000L, "trackA")
        assertNotNull(first)
        assertEquals(9_480L, first!!.rawSeekTargetMs)
        assertEquals(10_000_000L, first.targetPositionUs)
        assertTrue(controller.isDisplayActive())
        assertEquals(first, controller.takeForFlush())
        assertTrue(controller.isPending(first.token))

        // 4608 frames @ 44.1 kHz => 104.49 ms observed codec frame; adaptive offset = ceil(313.333 + 104.49 + 8) = 426 ms.
        controller.noteObservedFrameDuration("trackA", 104_490L)
        val second = controller.arm(10_000L, "trackA")
        assertNotNull(second)
        assertEquals(9_574L, second!!.rawSeekTargetMs)
        assertTrue(second.token > first.token)

        controller.finish(first.token)
        assertFalse(controller.isPending(first.token))
        assertTrue(controller.isPending(second.token))
        controller.markDisplayCompleted(second.token)
        assertFalse(controller.isDisplayActive())

        // Unknown tracks keep the conservative 520 ms offset; near-start targets clamp at zero.
        val unknown = controller.arm(1_000L, "trackB")
        assertEquals(480L, unknown!!.rawSeekTargetMs)
        val nearStart = controller.arm(400L, null)
        assertEquals(0L, nearStart!!.rawSeekTargetMs)

        controller.cancel()
        assertFalse(controller.isPending(unknown.token))
        assertFalse(controller.isPending(nearStart.token))
        assertFalse(controller.isDisplayActive())
    }
}
