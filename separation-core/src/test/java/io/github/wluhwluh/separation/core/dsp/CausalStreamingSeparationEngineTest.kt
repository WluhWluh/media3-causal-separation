package io.github.wluhwluh.separation.core.dsp

import io.github.wluhwluh.separation.core.model.BlockProcessMetrics
import io.github.wluhwluh.separation.core.model.EngineFormatFailureReason
import io.github.wluhwluh.separation.core.model.PcmEncoding
import io.github.wluhwluh.separation.core.model.SeparationAudioFormat
import io.github.wluhwluh.separation.core.runtime.SourceSeparationInferenceSession
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sin
import kotlin.math.sqrt

class CausalStreamingSeparationEngineTest {

    private enum class FakeMode {
        HALF_VOCAL,
        FULL_VOCAL,
        LOW_BAND_VOCAL,
    }

    /**
     * Deterministic in-memory fake [SourceSeparationInferenceSession] exercising multi-slot
     * isolation, frequency-selective resampled residual separation, per-slot NaN injection, and
     * mid-block cancellation hooks on the pure-Kotlin FP32 reference DSP path.
     */
    private class FakeInferenceSession(
        var mode: FakeMode = FakeMode.HALF_VOCAL,
    ) : SourceSeparationInferenceSession {
        override val actualCpuThreads: Int = 4

        var activePairCount: Int = 1
            private set
        val configurePairCountHistory = ArrayList<Int>()
        val resetPairCacheCalls = ArrayList<Int>()
        var resetCachesCount: Int = 0
            private set
        var totalRunPairCalls: Int = 0
            private set
        var closed: Boolean = false
            private set

        private val perPairCallCount = IntArray(24)
        private val lookaheadFloats = CausalStreamingSeparationEngine.LOOKAHEAD_FRAMES * BsLocoRgFrontEnd.BINS * 4
        private val perPairPackedRing = Array(24) { FloatArray(lookaheadFloats) }
        private val alignedScratch = FloatArray(CausalStreamingSeparationEngine.FRAMES_PER_BLOCK * BsLocoRgFrontEnd.BINS * 4)
        var injectNonFinitePair: Int = -1
        var injectNonFiniteCallIndex: Int = -1
        var injectNonFiniteValue: Float = Float.NaN
        var onBeforeRunPair: ((pairIndex: Int, packedInput: FloatArray) -> Unit)? = null

        override fun configurePairCount(pairCount: Int) {
            activePairCount = pairCount
            configurePairCountHistory.add(pairCount)
            perPairPackedRing.forEach { it.fill(0.0f) }
        }

        override fun ensurePairCapacity(minPairCount: Int) {
            if (minPairCount > activePairCount) {
                activePairCount = minPairCount
            }
        }

        override fun runPair(
            pairIndex: Int,
            packedInput: FloatArray,
            envInput: FloatArray,
            vocalOutput: FloatArray,
        ) {
            require(pairIndex in 0 until activePairCount) {
                "pairIndex $pairIndex out of configured activePairCount=$activePairCount"
            }
            onBeforeRunPair?.invoke(pairIndex, packedInput)
            val callIdx = perPairCallCount[pairIndex]++
            totalRunPairCalls++

            val ring = perPairPackedRing[pairIndex]
            val keepFloats = alignedScratch.size - lookaheadFloats
            System.arraycopy(ring, 0, alignedScratch, 0, lookaheadFloats)
            System.arraycopy(packedInput, 0, alignedScratch, lookaheadFloats, keepFloats)
            System.arraycopy(packedInput, keepFloats, ring, 0, lookaheadFloats)

            if (pairIndex == injectNonFinitePair && callIdx == injectNonFiniteCallIndex) {
                alignedScratch.copyInto(vocalOutput, 0, 0, vocalOutput.size)
                vocalOutput[1234] = injectNonFiniteValue
                return
            }

            when (mode) {
                FakeMode.HALF_VOCAL -> {
                    for (i in vocalOutput.indices) {
                        vocalOutput[i] = alignedScratch[i] * 0.5f
                    }
                }
                FakeMode.FULL_VOCAL -> {
                    System.arraycopy(alignedScratch, 0, vocalOutput, 0, vocalOutput.size)
                }
                FakeMode.LOW_BAND_VOCAL -> {
                    // Keep bins [0, 200) (< ~4.3 kHz at 44.1 kHz) as vocal; zero higher bins.
                    val frames = CausalStreamingSeparationEngine.FRAMES_PER_BLOCK
                    val bins = BsLocoRgFrontEnd.BINS
                    val cutoffBin = 200
                    for (t in 0 until frames) {
                        val frameBase = t * bins * 4
                        val copyFloats = cutoffBin * 4
                        System.arraycopy(alignedScratch, frameBase, vocalOutput, frameBase, copyFloats)
                        vocalOutput.fill(0.0f, frameBase + copyFloats, frameBase + bins * 4)
                    }
                }
            }
        }

        override fun resetPairCache(pairIndex: Int) {
            resetPairCacheCalls.add(pairIndex)
            perPairPackedRing[pairIndex].fill(0.0f)
        }

        override fun resetCaches() {
            resetCachesCount++
            perPairCallCount.fill(0)
            perPairPackedRing.forEach { it.fill(0.0f) }
        }

        override fun close() {
            closed = true
        }
    }

    private class StemCollector(private val channelCount: Int) : StemOutputConsumer {
        private val vocalChunks = ArrayList<FloatArray>()
        private val accompChunks = ArrayList<FloatArray>()
        var totalFrames: Int = 0
            private set

        override fun onStems(vocalInterleaved: FloatArray, accompInterleaved: FloatArray, frameCount: Int) {
            val n = frameCount * channelCount
            vocalChunks.add(vocalInterleaved.copyOf(n))
            accompChunks.add(accompInterleaved.copyOf(n))
            totalFrames += frameCount
        }

        fun vocalArray(): FloatArray = concat(vocalChunks)
        fun accompArray(): FloatArray = concat(accompChunks)

        private fun concat(chunks: List<FloatArray>): FloatArray {
            val out = FloatArray(totalFrames * channelCount)
            var pos = 0
            for (c in chunks) {
                System.arraycopy(c, 0, out, pos, c.size)
                pos += c.size
            }
            return out
        }
    }

    @Test
    fun `no-AGC unit-RMS pipeline achieves exact minus-40 dB scale equivariance and matches Phase 0 golden replay`() {
        // 1. Synthetic -40 dB vs 0 dB gain equivariance on the full engine (No-AGC).
        val halfSession = FakeInferenceSession(mode = FakeMode.HALF_VOCAL)
        val synthEngine = CausalStreamingSeparationEngine(halfSession)
        assertFalse(synthEngine.isUsingNativeBlockDsp)
        assertTrue(
            synthEngine.reconfigure(SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_FLOAT))
                is AudioFormatValidationResult.Supported,
        )

        val n = 12_288
        val fullScale = FloatArray(n * 2) { i ->
            val f = i / 2
            val ch = i and 1
            val freq = if (ch == 0) 440.0 else 660.0
            (0.45 * sin(2.0 * PI * freq * f / 44_100.0)).toFloat()
        }
        val minus40Db = FloatArray(fullScale.size) { i -> fullScale[i] * 0.01f }

        val col0 = StemCollector(2)
        assertTrue(synthEngine.process(fullScale, n, onOutput = col0))
        assertTrue(synthEngine.drainEos(onOutput = col0))

        synthEngine.reset()
        val colM40 = StemCollector(2)
        assertTrue(synthEngine.process(minus40Db, n, onOutput = colM40))
        assertTrue(synthEngine.drainEos(onOutput = colM40))
        synthEngine.close()

        val v0 = col0.vocalArray()
        val vM40Scaled = FloatArray(v0.size) { i -> colM40.vocalArray()[i] * 100.0f }
        val equivarianceSnr = snrDb(vM40Scaled, v0)
        assertTrue("Expected -40 dB scale equivariance SNR > 105 dB, got $equivarianceSnr dB", equivarianceSnr > 105.0)

        // 2. Phase 0 PyTorch golden 44.1 kHz 6-block replay (verifying full STFT + s_ring + WOLA + residual).
        val mix44k = loadGoldenFloats("golden-v2/stream44k_mix_stereo.f32")
        val allVocalCore = loadGoldenFloats("golden-v2/stream44k_all_vocal_core.f32")
        val refVocalPcm = loadGoldenFloats("golden-v2/stream44k_vocal_pcm.f32")
        val refAccompPcm = loadGoldenFloats("golden-v2/stream44k_accomp_pcm.f32")
        val refM40VocalPcm = loadGoldenFloats("golden-v2/stream44k_minus40db_vocal_pcm.f32")

        val blockSpecFloats = 8 * BsLocoRgFrontEnd.BINS * 4
        var blockCursor = 0
        val goldenSession = object : SourceSeparationInferenceSession {
            override val actualCpuThreads: Int = 1
            override fun configurePairCount(pairCount: Int) = Unit
            override fun ensurePairCapacity(minPairCount: Int) = Unit
            override fun runPair(pairIndex: Int, packedInput: FloatArray, envInput: FloatArray, vocalOutput: FloatArray) {
                val b = blockCursor++
                if (b < 6) {
                    System.arraycopy(allVocalCore, b * blockSpecFloats, vocalOutput, 0, blockSpecFloats)
                } else {
                    vocalOutput.fill(0.0f)
                }
            }
            override fun resetPairCache(pairIndex: Int) = Unit
            override fun resetCaches() { blockCursor = 0 }
            override fun close() = Unit
        }

        val goldenEngine = CausalStreamingSeparationEngine(goldenSession)
        assertTrue(
            goldenEngine.reconfigure(SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_FLOAT))
                is AudioFormatValidationResult.Supported,
        )
        val goldenCol = StemCollector(2)
        val totalFrames = mix44k.size / 2
        assertTrue(goldenEngine.process(mix44k, totalFrames, onOutput = goldenCol))
        // The 6 real blocks emit exactly 24,576 - 3,584 = 20,992 aligned frames depending solely on blocks 0..5.
        val realAlignedFrames = totalFrames - CausalStreamingSeparationEngine.TOTAL_DELAY_SAMPLES
        assertEquals(realAlignedFrames, goldenCol.totalFrames)
        val realAlignedFloats = realAlignedFrames * 2
        val vocalGoldenSnr = snrDb(goldenCol.vocalArray(), refVocalPcm.copyOf(realAlignedFloats))
        val accompGoldenSnr = snrDb(goldenCol.accompArray(), refAccompPcm.copyOf(realAlignedFloats))
        assertTrue("Golden 44.1k vocal PCM SNR too low: $vocalGoldenSnr dB", vocalGoldenSnr > 125.0)
        assertTrue("Golden 44.1k accomp PCM SNR too low: $accompGoldenSnr dB", accompGoldenSnr > 125.0)

        // Replay at -40 dB input scale and compare directly against PyTorch stream44k_minus40db_vocal_pcm.
        goldenEngine.reset()
        val mix44kM40 = FloatArray(mix44k.size) { i -> mix44k[i] * 0.01f }
        val goldenM40Col = StemCollector(2)
        assertTrue(goldenEngine.process(mix44kM40, totalFrames, onOutput = goldenM40Col))
        val m40GoldenSnr = snrDb(goldenM40Col.vocalArray(), refM40VocalPcm.copyOf(realAlignedFloats))
        assertTrue("Golden -40 dB vocal PCM SNR too low: $m40GoldenSnr dB", m40GoldenSnr > 100.0)
        goldenEngine.close()
    }

    @Test
    fun `all 1 to 24ch layouts and Vorbis Opus mappings preserve exact identity and LFE bypass`() {
        data class LayoutCase(
            val label: String,
            val channelCount: Int,
            val channelMask: Int,
            val mapping: IntArray?,
            val expectedBypassPhys: IntArray,
        )

        val cases = listOf(
            LayoutCase("1.0 Mono", 1, ChannelPairPlan.LAYOUT_MONO, null, intArrayOf()),
            LayoutCase("2.0 Stereo", 2, ChannelPairPlan.LAYOUT_STEREO, null, intArrayOf()),
            LayoutCase("2.1 (LFE)", 3, ChannelPairPlan.LAYOUT_2POINT1, null, intArrayOf(2)),
            LayoutCase("3.0 (FC)", 3, ChannelPairPlan.LAYOUT_3POINT0, null, intArrayOf()),
            LayoutCase("4.0 Quad", 4, ChannelPairPlan.LAYOUT_QUAD, null, intArrayOf()),
            LayoutCase("4.0 Surround", 4, ChannelPairPlan.LAYOUT_SURROUND, null, intArrayOf()),
            LayoutCase("3.1", 4, ChannelPairPlan.LAYOUT_3POINT1, null, intArrayOf(3)),
            LayoutCase("5.0", 5, ChannelPairPlan.LAYOUT_5POINT0, null, intArrayOf()),
            LayoutCase("5.1 SMPTE", 6, ChannelPairPlan.LAYOUT_5POINT1, null, intArrayOf(3)),
            LayoutCase("5.1 Vorbis/Opus", 6, SeparationAudioFormat.NO_CHANNEL_MASK, intArrayOf(0, 2, 1, 5, 3, 4), intArrayOf(5)),
            LayoutCase("6.1 back", 7, ChannelPairPlan.LAYOUT_6POINT1_BACK, null, intArrayOf(3)),
            LayoutCase("6.1 side Vorbis/Opus", 7, SeparationAudioFormat.NO_CHANNEL_MASK, intArrayOf(0, 2, 1, 6, 5, 3, 4), intArrayOf(6)),
            LayoutCase("7.1 SMPTE", 8, ChannelPairPlan.LAYOUT_7POINT1, null, intArrayOf(3)),
            LayoutCase("7.1 Vorbis/Opus", 8, SeparationAudioFormat.NO_CHANNEL_MASK, intArrayOf(0, 2, 1, 7, 5, 6, 3, 4), intArrayOf(7)),
            LayoutCase("5.1.2", 8, ChannelPairPlan.LAYOUT_5POINT1POINT2, null, intArrayOf(3)),
            LayoutCase("5.1.4", 10, ChannelPairPlan.LAYOUT_5POINT1POINT4, null, intArrayOf(3)),
            LayoutCase("7.1.4 Atmos", 12, ChannelPairPlan.LAYOUT_7POINT1POINT4, null, intArrayOf(3)),
            LayoutCase("22.2 (24ch)", 24, ChannelPairPlan.LAYOUT_22POINT2, null, intArrayOf(3, 23)),
        )

        val session = FakeInferenceSession(mode = FakeMode.HALF_VOCAL)
        val engine = CausalStreamingSeparationEngine(session)
        val totalFrames = 6_000

        for (tc in cases) {
            val format = SeparationAudioFormat(
                sampleRateHz = 44_100,
                channelCount = tc.channelCount,
                encoding = PcmEncoding.PCM_FLOAT,
                channelMask = tc.channelMask,
                outputChannelMapping = tc.mapping,
            )
            val result = engine.reconfigure(format)
            assertTrue("${tc.label}: expected Supported", result is AudioFormatValidationResult.Supported)
            val plan = (result as AudioFormatValidationResult.Supported).plan
            assertEquals(
                "${tc.label}: unexpected bypass physical slots",
                tc.expectedBypassPhys.toList(),
                plan.bypassChannels.toList(),
            )

            val input = FloatArray(totalFrames * tc.channelCount)
            for (f in 0 until totalFrames) {
                val base = f * tc.channelCount
                for (c in 0 until tc.channelCount) {
                    val freq = 80.0 + c * 95.0
                    input[base + c] = (0.35 * sin(2.0 * PI * freq * f / 44_100.0)).toFloat()
                }
            }

            val collector = StemCollector(tc.channelCount)
            var offset = 0
            while (offset < totalFrames) {
                val chunk = minOf(777, totalFrames - offset)
                assertTrue(engine.process(input, chunk, inputOffsetFrames = offset, onOutput = collector))
                offset += chunk
            }
            assertTrue(engine.drainEos(onOutput = collector))

            assertEquals("${tc.label}: totalOutputFrames mismatch", totalFrames.toLong(), engine.totalOutputFrames)
            assertEquals("${tc.label}: collector frames mismatch", totalFrames, collector.totalFrames)

            val vocal = collector.vocalArray()
            val accomp = collector.accompArray()
            val bypassSet = tc.expectedBypassPhys.toSet()

            var maxIdentityErr = 0.0f
            var maxBypassVocal = 0.0f
            var maxBypassAccompErr = 0.0f
            for (f in 0 until totalFrames) {
                val base = f * tc.channelCount
                for (c in 0 until tc.channelCount) {
                    val v = vocal[base + c]
                    val a = accomp[base + c]
                    val orig = input[base + c]
                    val err = abs((v + a) - orig)
                    if (err > maxIdentityErr) maxIdentityErr = err
                    if (c in bypassSet) {
                        if (abs(v) > maxBypassVocal) maxBypassVocal = abs(v)
                        val bErr = abs(a - orig)
                        if (bErr > maxBypassAccompErr) maxBypassAccompErr = bErr
                    }
                }
            }
            assertTrue("${tc.label}: identity err=$maxIdentityErr", maxIdentityErr < 1e-5f)
            assertEquals("${tc.label}: LFE/LFE2 vocal must stay strictly 0", 0.0f, maxBypassVocal, 0.0f)
            assertEquals("${tc.label}: LFE/LFE2 accomp must be bit-exact 0-offset aligned", 0.0f, maxBypassAccompErr, 0.0f)
        }
        engine.close()
    }

    @Test
    fun `resampled residual path preserves 96 kHz ultrasonics phase alignment and exact frame count`() {
        val session = FakeInferenceSession(mode = FakeMode.LOW_BAND_VOCAL)
        val engine = CausalStreamingSeparationEngine(session)

        val rate = 96_000
        val ch = 6
        val n = 24_000 // 250 ms at 96 kHz
        val format96k = SeparationAudioFormat(
            sampleRateHz = rate,
            channelCount = ch,
            encoding = PcmEncoding.PCM_24BIT,
            channelMask = ChannelPairPlan.LAYOUT_5POINT1,
        )
        assertTrue(engine.reconfigure(format96k) is AudioFormatValidationResult.Supported)

        val input = FloatArray(n * ch)
        val pure1k = FloatArray(n)
        val pure24k = FloatArray(n)
        for (f in 0 until n) {
            val s1k = (0.30 * sin(2.0 * PI * 1_000.0 * f / rate)).toFloat()
            val s24k = (0.25 * sin(2.0 * PI * 24_000.0 * f / rate)).toFloat()
            val lfe = (0.40 * sin(2.0 * PI * 60.0 * f / rate)).toFloat()
            pure1k[f] = s1k
            pure24k[f] = s24k
            val base = f * ch
            input[base + 0] = s1k + s24k
            input[base + 1] = s1k + s24k
            input[base + 2] = s1k + s24k
            input[base + 3] = lfe
            input[base + 4] = s24k
            input[base + 5] = s24k
        }

        val collector = StemCollector(ch)
        var offset = 0
        while (offset < n) {
            val chunk = minOf(1_920, n - offset)
            assertTrue(engine.process(input, chunk, inputOffsetFrames = offset, onOutput = collector))
            offset += chunk
        }
        assertTrue(engine.drainEos(onOutput = collector))
        assertEquals(n.toLong(), engine.totalOutputFrames)

        val vocal = collector.vocalArray()
        val accomp = collector.accompArray()

        var maxIdentityErr = 0.0f
        var maxLfeVocal = 0.0f
        var maxLfeAccompErr = 0.0f
        for (f in 0 until n) {
            val base = f * ch
            for (c in 0 until ch) {
                val err = abs((vocal[base + c] + accomp[base + c]) - input[base + c])
                if (err > maxIdentityErr) maxIdentityErr = err
            }
            maxLfeVocal = maxOf(maxLfeVocal, abs(vocal[base + 3]))
            maxLfeAccompErr = maxOf(maxLfeAccompErr, abs(accomp[base + 3] - input[base + 3]))
        }
        assertTrue("Resampled residual identity err=$maxIdentityErr", maxIdentityErr < 1e-5f)
        assertEquals("LFE vocal must be 0 in resampled residual path", 0.0f, maxLfeVocal, 0.0f)
        assertEquals("LFE accomp must be bit-exact in resampled residual path", 0.0f, maxLfeAccompErr, 0.0f)

        val start = 4_096
        val end = n - 4_096
        val flVocal = FloatArray(end - start) { i -> vocal[(start + i) * ch + 0] }
        val fcVocal = FloatArray(end - start) { i -> vocal[(start + i) * ch + 2] }
        val flAccomp = FloatArray(end - start) { i -> accomp[(start + i) * ch + 0] }
        val blAccomp = FloatArray(end - start) { i -> accomp[(start + i) * ch + 4] }
        val blVocal = FloatArray(end - start) { i -> vocal[(start + i) * ch + 4] }
        val ref1k = pure1k.copyOfRange(start, end)
        val ref24k = pure24k.copyOfRange(start, end)

        val snrFl1k = snrDb(flVocal, ref1k)
        val snrFc1k = snrDb(fcVocal, ref1k)
        val snrFl24k = snrDb(flAccomp, ref24k)
        val snrBl24k = snrDb(blAccomp, ref24k)
        val blVocalRms = rms(blVocal)

        assertTrue("FL 1 kHz phase-aligned SNR too low: $snrFl1k dB", snrFl1k > 40.0)
        assertTrue("FC mono 1 kHz phase-aligned SNR too low: $snrFc1k dB", snrFc1k > 40.0)
        assertTrue("FL 24 kHz ultrasonic retention SNR too low: $snrFl24k dB", snrFl24k > 38.0)
        assertTrue("BL pure 24 kHz ultrasonic retention SNR too low: $snrBl24k dB", snrBl24k > 55.0)
        assertTrue("BL ultrasonic leaked into vocal: rms=$blVocalRms", blVocalRms < 1e-3)

        val rates = intArrayOf(16_000, 44_100, 48_000, 96_000, 192_000)
        val lengths = intArrayOf(0, 1, 10, 1_500, 2_560, 3_000, 4_096, 7_777)
        for (sr in rates) {
            assertTrue(
                engine.reconfigure(SeparationAudioFormat(sr, 2, PcmEncoding.PCM_FLOAT))
                    is AudioFormatValidationResult.Supported,
            )
            for (len in lengths) {
                engine.reset()
                val buf = FloatArray(len * 2) { i -> (0.2 * sin(0.05 * i)).toFloat() }
                val col = StemCollector(2)
                assertTrue(engine.process(buf, len, onOutput = col))
                assertTrue(engine.drainEos(onOutput = col))
                assertTrue(engine.drainEos(onOutput = col))
                assertEquals("rate=$sr len=$len frame conservation failed", len.toLong(), engine.totalOutputFrames)
                assertEquals("rate=$sr len=$len collector count failed", len, col.totalFrames)
            }
        }
        engine.close()
    }

    @Test
    fun `non-silent start and end have zero clipping across 44_1 kHz and 48 kHz`() {
        val session = FakeInferenceSession(mode = FakeMode.FULL_VOCAL)
        val engine = CausalStreamingSeparationEngine(session)
        val lengths = intArrayOf(500, 2_560, 3_000, 4_096, 7_000, 9_000)

        for (sr in intArrayOf(44_100, 48_000)) {
            assertTrue(
                engine.reconfigure(SeparationAudioFormat(sr, 2, PcmEncoding.PCM_16BIT))
                    is AudioFormatValidationResult.Supported,
            )
            val maxAllowedPeak = if (sr == 44_100) 1.05f else 1.25f

            for (len in lengths) {
                engine.reset()
                val input = FloatArray(len * 2)
                for (f in 0 until len) {
                    val s = (0.9 * cos(2.0 * PI * 440.0 * f / sr)).toFloat()
                    input[f * 2] = s
                    input[f * 2 + 1] = -s
                }
                val col = StemCollector(2)
                assertTrue(engine.process(input, len, onOutput = col))
                assertTrue(engine.drainEos(onOutput = col))
                assertEquals(len, col.totalFrames)

                val vocal = col.vocalArray()
                val accomp = col.accompArray()
                var maxAbs = 0.0f
                for (i in vocal.indices) {
                    assertTrue("Non-finite vocal at sr=$sr len=$len i=$i", vocal[i].isFinite())
                    assertTrue("Non-finite accomp at sr=$sr len=$len i=$i", accomp[i].isFinite())
                    maxAbs = maxOf(maxAbs, abs(vocal[i]), abs(accomp[i]))
                }
                assertTrue(
                    "Clipping / tail pop at sr=$sr len=$len: maxAbs=$maxAbs > $maxAllowedPeak",
                    maxAbs <= maxAllowedPeak,
                )
            }
        }
        engine.close()
    }

    @Test
    fun `primeHistory warms STFT context while preserving exact 0-offset alignment across 44_1 kHz and 48 kHz`() {
        val session = FakeInferenceSession(mode = FakeMode.FULL_VOCAL)
        val engine = CausalStreamingSeparationEngine(session)

        // 1. 44.1 kHz verification: continuous 440 Hz cosine split into 1536 history + 8192 stream.
        val histLen = CausalStreamingSeparationEngine.WOLA_DELAY_SAMPLES
        val streamLen = 8_192
        val fullSignal = FloatArray((histLen + streamLen) * 2)
        for (f in 0 until histLen + streamLen) {
            val s = (0.5 * cos(2.0 * PI * 440.0 * (f - histLen) / 44_100.0)).toFloat()
            fullSignal[f * 2] = s
            fullSignal[f * 2 + 1] = s
        }
        val streamSlice = fullSignal.copyOfRange(histLen * 2, (histLen + streamLen) * 2)

        assertTrue(
            engine.reconfigure(SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_FLOAT))
                is AudioFormatValidationResult.Supported,
        )

        var coldFrame0Packed: FloatArray? = null
        session.onBeforeRunPair = { _, packed ->
            if (coldFrame0Packed == null) {
                coldFrame0Packed = packed.copyOf(BsLocoRgFrontEnd.BINS * 4)
            }
        }
        val coldCol = StemCollector(2)
        assertTrue(engine.process(streamSlice, streamLen, onOutput = coldCol))
        assertTrue(engine.drainEos(onOutput = coldCol))

        engine.reset()
        engine.primeHistory(fullSignal, histLen)
        assertEquals(0L, engine.totalInputFrames)
        assertEquals(0L, engine.totalOutputFrames)

        var primedFrame0Packed: FloatArray? = null
        session.onBeforeRunPair = { _, packed ->
            if (primedFrame0Packed == null) {
                primedFrame0Packed = packed.copyOf(BsLocoRgFrontEnd.BINS * 4)
            }
        }
        val primedCol = StemCollector(2)
        assertTrue(engine.process(streamSlice, streamLen, onOutput = primedCol))
        assertTrue(engine.drainEos(onOutput = primedCol))

        assertEquals(streamLen, primedCol.totalFrames)
        val primedVocal = primedCol.vocalArray()
        val openingSnr = snrDb(
            primedVocal.copyOfRange(0, histLen * 2),
            streamSlice.copyOfRange(0, histLen * 2),
        )
        assertTrue("Primed opening 1536 samples should align 1:1 with streamSlice: SNR=$openingSnr dB", openingSnr > 100.0)

        // Cold start has a sharp 0 -> 0.5 step creating broadband leakage; primed start is clean.
        val coldLeak = highBinEnergy(coldFrame0Packed!!, startBin = 100)
        val primedLeak = highBinEnergy(primedFrame0Packed!!, startBin = 100)
        val leakReductionDb = 10.0 * ln((coldLeak + 1e-18) / (primedLeak + 1e-18)) / ln(10.0)
        assertTrue(
            "Expected primeHistory to suppress Frame 0 step leakage > 20 dB, got $leakReductionDb dB",
            leakReductionDb > 20.0,
        )

        // 2. Resampled residual path (48 kHz) primeHistory preserves exact 0-offset alignment and frame conservation.
        session.onBeforeRunPair = null
        assertTrue(
            engine.reconfigure(SeparationAudioFormat(48_000, 2, PcmEncoding.PCM_FLOAT))
                is AudioFormatValidationResult.Supported,
        )
        val hist48k = 1_672
        val stream48kLen = 6_000
        val full48k = FloatArray((hist48k + stream48kLen) * 2) { i ->
            (0.45 * cos(2.0 * PI * 440.0 * (i / 2 - hist48k) / 48_000.0)).toFloat()
        }
        val stream48k = full48k.copyOfRange(hist48k * 2, (hist48k + stream48kLen) * 2)
        engine.primeHistory(full48k, hist48k)
        assertEquals(0L, engine.totalInputFrames)
        assertEquals(0L, engine.totalOutputFrames)

        val col48k = StemCollector(2)
        assertTrue(engine.process(stream48k, stream48kLen, onOutput = col48k))
        assertTrue(engine.drainEos(onOutput = col48k))
        assertEquals(stream48kLen, col48k.totalFrames)
        val snr48k = snrDb(
            col48k.vocalArray().copyOfRange(512 * 2, (stream48kLen - 512) * 2),
            stream48k.copyOfRange(512 * 2, (stream48kLen - 512) * 2),
        )
        assertTrue("48 kHz primed output must remain 0-offset aligned: SNR=$snr48k dB", snr48k > 50.0)
        engine.close()
    }

    @Test
    fun `input and output non-finite values self-heal per slot without poisoning next blocks`() {
        val session = FakeInferenceSession(mode = FakeMode.HALF_VOCAL)
        val engine = CausalStreamingSeparationEngine(session)

        assertTrue(
            engine.reconfigure(
                SeparationAudioFormat(44_100, 6, PcmEncoding.PCM_FLOAT, ChannelPairPlan.LAYOUT_5POINT1),
            ) is AudioFormatValidationResult.Supported,
        )

        val totalFrames = 4_096 * 3
        val input = FloatArray(totalFrames * 6)
        for (f in 0 until totalFrames) {
            val base = f * 6
            for (c in 0 until 6) {
                input[base + c] = (0.3 * sin(2.0 * PI * (220.0 + c * 110.0) * f / 44_100.0)).toFloat()
            }
        }
        input[100 * 6 + 0] = Float.NaN
        input[200 * 6 + 3] = Float.POSITIVE_INFINITY
        input[300 * 6 + 4] = Float.NEGATIVE_INFINITY

        session.injectNonFinitePair = 1
        session.injectNonFiniteCallIndex = 1
        session.injectNonFiniteValue = Float.NaN

        val metricsList = ArrayList<BlockProcessMetrics>()
        val collector = StemCollector(6)
        assertTrue(
            engine.process(
                interleavedInput = input,
                frameCount = totalFrames,
                onMetrics = { metricsList.add(it) },
                onOutput = collector,
            ),
        )
        assertTrue(engine.drainEos(onMetrics = { metricsList.add(it) }, onOutput = collector))
        assertEquals(totalFrames, collector.totalFrames)

        assertFalse(metricsList[0].nonFiniteRecovered)
        assertTrue(metricsList[1].nonFiniteRecovered)
        assertFalse(metricsList[2].nonFiniteRecovered)

        assertEquals(listOf(1), session.resetPairCacheCalls)

        val vocal = collector.vocalArray()
        val accomp = collector.accompArray()
        for (i in vocal.indices) {
            assertTrue("Vocal contained non-finite at $i", vocal[i].isFinite())
            assertTrue("Accomp contained non-finite at $i", accomp[i].isFinite())
        }

        var block1Slot1VocalPeak = 0.0f
        var block1Slot0VocalPeak = 0.0f
        for (f in 2_560 until 2_560 + 4_096) {
            block1Slot1VocalPeak = maxOf(block1Slot1VocalPeak, abs(vocal[f * 6 + 4]), abs(vocal[f * 6 + 5]))
            block1Slot0VocalPeak = maxOf(block1Slot0VocalPeak, abs(vocal[f * 6 + 0]))
        }
        assertEquals("Faulted slot 1 must output 0 vocal on Block 1", 0.0f, block1Slot1VocalPeak, 0.0f)
        assertTrue("Healthy slot 0 must stay separated on Block 1", block1Slot0VocalPeak > 0.05f)

        var block2Slot1VocalPeak = 0.0f
        for (f in 6_656 until 6_656 + 4_096) {
            block2Slot1VocalPeak = maxOf(block2Slot1VocalPeak, abs(vocal[f * 6 + 4]))
        }
        assertTrue("Slot 1 failed to recover on Block 2: peak=$block2Slot1VocalPeak", block2Slot1VocalPeak > 0.05f)
        engine.close()
    }

    @Test
    fun `cross-slot cancellation aborts remaining pairs and reset restores bit-exact determinism`() {
        val session = FakeInferenceSession(mode = FakeMode.HALF_VOCAL)
        val engine = CausalStreamingSeparationEngine(session)

        assertTrue(
            engine.reconfigure(
                SeparationAudioFormat(44_100, 12, PcmEncoding.PCM_FLOAT, ChannelPairPlan.LAYOUT_7POINT1POINT4),
            ) is AudioFormatValidationResult.Supported,
        )

        val blockFrames = 4_096
        val input = FloatArray(blockFrames * 12) { i -> (0.25 * sin(0.013 * i)).toFloat() }
        val genBeforeCancel = engine.currentGeneration()

        session.onBeforeRunPair = { pairIndex, _ ->
            if (pairIndex == 1) {
                engine.cancelPending()
            }
        }

        val cancelledCol = StemCollector(12)
        val completed = engine.process(
            interleavedInput = input,
            frameCount = blockFrames,
            expectedGeneration = genBeforeCancel,
            onOutput = cancelledCol,
        )
        assertFalse("Expected cancellation to return false", completed)
        assertEquals("Pairs 2..5 should have been skipped", 2, session.totalRunPairCalls)
        assertEquals("Cancelled block must not emit output", 0, cancelledCol.totalFrames)

        assertFalse(
            engine.process(
                interleavedInput = input,
                frameCount = blockFrames,
                expectedGeneration = genBeforeCancel,
                onOutput = cancelledCol,
            ),
        )

        session.onBeforeRunPair = null
        engine.reset()
        val run1 = StemCollector(12)
        assertTrue(engine.process(input, blockFrames, onOutput = run1))
        assertTrue(engine.drainEos(onOutput = run1))

        engine.reset()
        val run2 = StemCollector(12)
        assertTrue(engine.process(input, blockFrames, onOutput = run2))
        assertTrue(engine.drainEos(onOutput = run2))

        assertTrue(run1.vocalArray().contentEquals(run2.vocalArray()))
        assertTrue(run1.accompArray().contentEquals(run2.accompArray()))
        engine.close()
    }

    @Test
    fun `reconfigure validates format boundaries reuses session slots and closes idempotently`() {
        val session = FakeInferenceSession(mode = FakeMode.HALF_VOCAL)
        val engine = CausalStreamingSeparationEngine(session)

        val lowRate = engine.reconfigure(SeparationAudioFormat(8_000, 2, PcmEncoding.PCM_16BIT))
        assertEquals(
            EngineFormatFailureReason.UNSUPPORTED_SAMPLE_RATE,
            (lowRate as AudioFormatValidationResult.Unsupported).reason,
        )
        assertFalse(engine.isConfigured)

        val tooManyCh = engine.reconfigure(SeparationAudioFormat(44_100, 25, PcmEncoding.PCM_16BIT))
        assertEquals(
            EngineFormatFailureReason.UNSUPPORTED_CHANNEL_COUNT,
            (tooManyCh as AudioFormatValidationResult.Unsupported).reason,
        )

        val badMap = engine.reconfigure(
            SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_16BIT, outputChannelMapping = intArrayOf(0, 0)),
        )
        assertEquals(
            EngineFormatFailureReason.INVALID_CHANNEL_MAPPING,
            (badMap as AudioFormatValidationResult.Unsupported).reason,
        )

        assertTrue(engine.reconfigure(SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_16BIT)) is AudioFormatValidationResult.Supported)
        assertTrue(engine.reconfigure(SeparationAudioFormat(48_000, 6, PcmEncoding.PCM_16BIT, ChannelPairPlan.LAYOUT_5POINT1)) is AudioFormatValidationResult.Supported)
        assertTrue(engine.reconfigure(SeparationAudioFormat(48_000, 12, PcmEncoding.PCM_FLOAT, ChannelPairPlan.LAYOUT_7POINT1POINT4)) is AudioFormatValidationResult.Supported)
        assertTrue(engine.reconfigure(SeparationAudioFormat(48_000, 2, PcmEncoding.PCM_FLOAT)) is AudioFormatValidationResult.Supported)
        assertTrue(engine.reconfigure(SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_16BIT)) is AudioFormatValidationResult.Supported)

        assertEquals(listOf(1, 3, 6, 1, 1), session.configurePairCountHistory)
        assertEquals(5, session.resetCachesCount)

        engine.close()
        engine.close()
        assertTrue(session.closed)
        assertFalse(engine.isConfigured)
    }

    @Test
    fun `block metrics scale budget by playbackSpeed and report accurate RTF`() {
        var fakeClockNs = 1_000_000_000L
        val session = FakeInferenceSession(mode = FakeMode.HALF_VOCAL)
        session.onBeforeRunPair = { _, _ ->
            fakeClockNs += 30_000_000L
        }
        val engine = CausalStreamingSeparationEngine(
            session = session,
            nanoTimeProvider = { fakeClockNs },
        )
        assertTrue(
            engine.reconfigure(SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_FLOAT))
                is AudioFormatValidationResult.Supported,
        )

        val block = FloatArray(4_096 * 2) { 0.1f }
        val metrics = ArrayList<BlockProcessMetrics>()
        val noop = StemOutputConsumer { _, _, _ -> }

        assertTrue(engine.process(block, 4_096, playbackSpeed = 1.0f, onMetrics = { metrics.add(it) }, onOutput = noop))
        assertTrue(engine.process(block, 4_096, playbackSpeed = 4.0f, onMetrics = { metrics.add(it) }, onOutput = noop))

        assertEquals(2, metrics.size)
        assertEquals(30.0, metrics[0].elapsedMs, 1e-6)
        assertEquals(CausalStreamingSeparationEngine.BASE_BLOCK_BUDGET_MS, metrics[0].budgetMs, 1e-6)
        assertFalse(metrics[0].isOverBudget)
        assertEquals(1, metrics[0].pairCount)

        assertEquals(30.0, metrics[1].elapsedMs, 1e-6)
        assertEquals(CausalStreamingSeparationEngine.BASE_BLOCK_BUDGET_MS / 4.0, metrics[1].budgetMs, 1e-6)
        assertTrue(metrics[1].isOverBudget)
        assertTrue(metrics[1].rtf > 1.2)
        engine.close()
    }

    private fun loadGoldenFloats(resourcePath: String): FloatArray {
        val bytes = checkNotNull(javaClass.classLoader?.getResourceAsStream(resourcePath)) {
            "Missing test resource: $resourcePath"
        }.use { it.readBytes() }
        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        val out = FloatArray(buf.remaining())
        buf.get(out)
        return out
    }

    private companion object {
        fun snrDb(est: FloatArray, ref: FloatArray): Double {
            var sig = 0.0
            var err = 0.0
            for (i in ref.indices) {
                val r = ref[i].toDouble()
                val d = est[i].toDouble() - r
                sig += r * r
                err += d * d
            }
            return 10.0 * ln((sig + 1e-18) / (err + 1e-18)) / ln(10.0)
        }

        fun rms(x: FloatArray): Double {
            var sum = 0.0
            for (v in x) sum += v.toDouble() * v.toDouble()
            return sqrt(sum / x.size)
        }

        fun highBinEnergy(framePacked: FloatArray, startBin: Int): Double {
            var e = 0.0
            for (b in startBin until BsLocoRgFrontEnd.BINS) {
                val o = b * 4
                val lr = framePacked[o].toDouble()
                val li = framePacked[o + 1].toDouble()
                val rr = framePacked[o + 2].toDouble()
                val ri = framePacked[o + 3].toDouble()
                e += lr * lr + li * li + rr * rr + ri * ri
            }
            return e
        }
    }
}
