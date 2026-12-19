package io.github.wluhwluh.separation.core.dsp

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.sin

class CausalFrontEndAndWolaTest {

    @Test
    fun `streaming FP32 STFT to WOLA identity loopback with fused s_t achieves over 125 dB interior SNR`() {
        val blockFrames = BsLocoRgFrontEnd.BLOCK_SAMPLES
        val delay = BsLocoRgFrontEnd.WOLA_DELAY_SAMPLES
        val signalFrames = blockFrames * 4 + 777 // non-block-aligned non-silent ending
        val sr = BsLocoRgFrontEnd.SAMPLE_RATE.toDouble()

        val signal = FloatArray(signalFrames * 2)
        for (i in 0 until signalFrames) {
            val t = 2.0 * Math.PI * i / sr
            signal[i * 2] = (0.45 * sin(220.0 * t) + 0.30 * sin(1760.0 * t) + 0.15 * sin(7040.0 * t)).toFloat()
            signal[i * 2 + 1] = (0.40 * sin(330.0 * t) + 0.35 * sin(2640.0 * t) + 0.15 * sin(9500.0 * t)).toFloat()
        }

        val frontEnd = BsLocoRgFrontEnd()
        val wola = StreamingWolaSynthesiser()
        val inBuf = FloatArray((delay + blockFrames) * 2)
        val packed = FloatArray(BsLocoRgFrontEnd.FRAMES_PER_BLOCK * BsLocoRgFrontEnd.BINS * 4)
        val alignedEnv = FloatArray(BsLocoRgFrontEnd.FRAMES_PER_BLOCK * BsLocoRgFrontEnd.ENV_BANDS * 4)
        val sT = FloatArray(BsLocoRgFrontEnd.FRAMES_PER_BLOCK)
        val blockOut = FloatArray(blockFrames * 2)

        // Pad input with >= 1536 trailing zeros to a multiple of blockFrames so EOS drains at norm == 2.0.
        val paddedFrames = ((signalFrames + delay + blockFrames - 1) / blockFrames) * blockFrames
        val paddedIn = FloatArray(paddedFrames * 2)
        System.arraycopy(signal, 0, paddedIn, 0, signal.size)

        val collected = FloatArray(paddedFrames * 2)
        val numBlocks = paddedFrames / blockFrames
        for (b in 0 until numBlocks) {
            System.arraycopy(paddedIn, b * blockFrames * 2, inBuf, delay * 2, blockFrames * 2)
            frontEnd.analyzeBlockNormalized(inBuf, packed, alignedEnv, sT)
            System.arraycopy(inBuf, blockFrames * 2, inBuf, 0, delay * 2)
            wola.addBlockAndPop(packed, blockOut, frameScales = sT)
            System.arraycopy(blockOut, 0, collected, b * blockFrames * 2, blockFrames * 2)
        }

        // Discard initial 1536 warmup samples; the next `signalFrames` samples align 1:1 with `signal`.
        val alignedOut = collected.copyOfRange(delay * 2, (delay + signalFrames) * 2)
        var maxAbsOut = 0.0f
        for (v in alignedOut) {
            assertTrue("Non-finite sample detected", v.isFinite())
            val a = abs(v)
            if (a > maxAbsOut) maxAbsOut = a
        }

        val edgeMargin = BsLocoRgFrontEnd.N_FFT
        val interiorSnrDb = snrDb(
            signal.copyOfRange(edgeMargin * 2, (signalFrames - edgeMargin) * 2),
            alignedOut.copyOfRange(edgeMargin * 2, (signalFrames - edgeMargin) * 2),
        )
        val fullSpanSnrDb = snrDb(signal, alignedOut)

        assertTrue("Expected interior loopback SNR > 125 dB, got $interiorSnrDb dB", interiorSnrDb > 125.0)
        assertTrue("Expected full-span (with hard step) SNR > 80 dB, got $fullSpanSnrDb dB", fullSpanSnrDb > 80.0)
        assertTrue("Non-silent EOS clipped/exploded: maxAbs=$maxAbsOut", maxAbsOut <= 1.05f)
    }

    @Test
    fun `front end matches Phase 0 PyTorch golden fixtures for block 0 and silence`() {
        val mix44k = loadGoldenFloats("golden-v1/stream44k_mix_stereo.f32")
        val refPacked = loadGoldenFloats("golden-v1/stream44k_b0_packed_norm.f32")
        val refSt = loadGoldenFloats("golden-v1/stream44k_b0_s_t.f32")
        val refEnv = loadGoldenFloats("golden-v1/stream44k_b0_env_band.f32")
        val refSilPacked = loadGoldenFloats("golden-v1/silence_b0_packed_norm.f32")
        val refSilEnv = loadGoldenFloats("golden-v1/silence_b0_env_band.f32")

        val fe = BsLocoRgFrontEnd()
        val delay = BsLocoRgFrontEnd.WOLA_DELAY_SAMPLES
        val block = BsLocoRgFrontEnd.BLOCK_SAMPLES
        val inBuf = FloatArray((delay + block) * 2)
        System.arraycopy(mix44k, 0, inBuf, delay * 2, block * 2)

        val packed = FloatArray(BsLocoRgFrontEnd.FRAMES_PER_BLOCK * BsLocoRgFrontEnd.BINS * 4)
        val env = FloatArray(BsLocoRgFrontEnd.FRAMES_PER_BLOCK * BsLocoRgFrontEnd.ENV_BANDS * 4)
        val sT = FloatArray(BsLocoRgFrontEnd.FRAMES_PER_BLOCK)
        fe.analyzeBlockNormalized(inBuf, packed, env, sT)

        val packedSnr = snrDb(refPacked, packed)
        val envSnr = snrDb(refEnv, env)
        val stSnr = snrDb(refSt, sT)
        assertTrue("Block 0 packed_norm SNR vs PyTorch golden too low: $packedSnr dB", packedSnr > 125.0)
        assertTrue("Block 0 env_band SNR vs PyTorch golden too low: $envSnr dB", envSnr > 125.0)
        assertTrue("Block 0 s_t SNR vs PyTorch golden too low: $stSnr dB", stSnr > 125.0)

        // Exact zero silence must match PyTorch golden with zero NaN/Inf.
        inBuf.fill(0.0f)
        fe.analyzeBlockNormalized(inBuf, packed, env, sT)
        for (i in packed.indices) {
            assertEquals("Silence packed_norm mismatch at $i", refSilPacked[i], packed[i], 1e-6f)
        }
        for (i in env.indices) {
            assertEquals("Silence env_band mismatch at $i", refSilEnv[i], env[i], 1e-6f)
        }
    }

    @Test
    fun `front end has strict zero lookahead for packed spectrum and BS40 transient envelope`() {
        val delay = BsLocoRgFrontEnd.WOLA_DELAY_SAMPLES
        val blockFrames = BsLocoRgFrontEnd.BLOCK_SAMPLES
        val inBufA = FloatArray((delay + blockFrames) * 2) { i -> sin(i * 0.017).toFloat() * 0.3f }
        val inBufB = inBufA.copyOf()

        // Mutate everything strictly after frame 3's window end: frame 3 spans [1536, 3584).
        val frame3EndSample = 3 * BsLocoRgFrontEnd.HOP + BsLocoRgFrontEnd.N_FFT
        for (i in (frame3EndSample * 2) until inBufB.size) {
            inBufB[i] = -inBufB[i] + 0.9f
        }

        val fe = BsLocoRgFrontEnd()
        val packedA = FloatArray(8 * BsLocoRgFrontEnd.BINS * 4)
        val packedB = FloatArray(8 * BsLocoRgFrontEnd.BINS * 4)
        val envA = FloatArray(8 * BsLocoRgFrontEnd.ENV_BANDS * 4)
        val envB = FloatArray(8 * BsLocoRgFrontEnd.ENV_BANDS * 4)
        val sTA = FloatArray(8)
        val sTB = FloatArray(8)

        fe.analyzeBlockNormalized(inBufA, packedA, envA, sTA)
        fe.analyzeBlockNormalized(inBufB, packedB, envB, sTB)

        // Frames 0..3 must be bit-identical (0.0 diff).
        for (i in 0 until (4 * BsLocoRgFrontEnd.BINS * 4)) {
            assertEquals("Future leak into packed frame 0..3 at $i", packedA[i], packedB[i], 0.0f)
        }
        for (i in 0 until (4 * BsLocoRgFrontEnd.ENV_BANDS * 4)) {
            assertEquals("Future leak into alignedEnv frame 0..3 at $i", envA[i], envB[i], 0.0f)
        }
        for (f in 0 until 4) {
            assertEquals("Future leak into s_t frame $f", sTA[f], sTB[f], 0.0f)
        }
    }

    @Test
    fun `alignEnvFrameBs40 reproduces exact BS40_VOCAL_ZONES repeat copy and pool rules`() {
        val fe = BsLocoRgFrontEnd()
        val src = FloatArray(BsLocoRgFrontEnd.SHORT_BINS * 4)
        for (b in 0 until BsLocoRgFrontEnd.SHORT_BINS) {
            for (c in 0 until 4) {
                src[b * 4 + c] = (b * 10 + c).toFloat()
            }
        }
        val dst = FloatArray(BsLocoRgFrontEnd.ENV_BANDS * 4)
        fe.alignEnvFrameBs40(src, dst, 0)

        // Zone 0: 6 env bins [0..5] repeated 2x -> bands [0..11]
        for (b in 0 until 12) {
            val expectedBin = b / 2
            assertEquals((expectedBin * 10 + 2).toFloat(), dst[b * 4 + 2], 0.0f)
        }
        // Zone 1: 8 env bins [6..13] copied 1:1 -> bands [12..19]
        for (i in 0 until 8) {
            assertEquals(((6 + i) * 10 + 3).toFloat(), dst[(12 + i) * 4 + 3], 0.0f)
        }
        // Zones 2..7: pooling (6x2, 5x4, 4x6, 3x8, 1x16, 1x18) covering bins [14..127] -> bands [20..39]
        val zoneCounts = intArrayOf(6, 5, 4, 3, 1, 1)
        val zonePools = intArrayOf(2, 4, 6, 8, 16, 18)
        var eCursor = 14
        var bCursor = 20
        for (z in zoneCounts.indices) {
            val pool = zonePools[z]
            repeat(zoneCounts[z]) {
                val expected = (0 until pool).sumOf { (eCursor + it) * 10 + 1 }.toFloat() / pool.toFloat()
                assertEquals("Zone $z band $bCursor mismatch", expected, dst[bCursor * 4 + 1], 1e-4f)
                eCursor += pool
                bCursor++
            }
        }
        assertEquals(128, eCursor)
        assertEquals(40, bCursor)
    }

    @Test
    fun `WOLA discards nonzero DC imaginary component matching numpy irfft and resets cleanly`() {
        val frames = 8
        val vocalClean = FloatArray(frames * BsLocoRgFrontEnd.BINS * 4)
        for (t in 0 until frames) {
            val base = t * BsLocoRgFrontEnd.BINS * 4
            vocalClean[base + 10 * 4] = 12.0f
            vocalClean[base + 10 * 4 + 2] = -8.0f
        }
        val vocalWithDcImag = vocalClean.copyOf()
        for (t in 0 until frames) {
            val base = t * BsLocoRgFrontEnd.BINS * 4
            vocalWithDcImag[base + 1] = 500.0f
            vocalWithDcImag[base + 3] = -750.0f
        }

        val wola = StreamingWolaSynthesiser(frames)
        val outClean = FloatArray(wola.blockSamples * 2)
        val outDirty = FloatArray(wola.blockSamples * 2)
        val outAfterReset = FloatArray(wola.blockSamples * 2)

        wola.addBlockAndPop(vocalClean, outClean)
        wola.reset()
        wola.addBlockAndPop(vocalWithDcImag, outDirty)
        wola.reset()
        wola.addBlockAndPop(vocalClean, outAfterReset)

        for (i in outClean.indices) {
            assertEquals("DC imag leaked at $i", outClean[i], outDirty[i], 0.0f)
            assertEquals("reset() non-deterministic at $i", outClean[i], outAfterReset[i], 0.0f)
        }
    }

    @Test
    fun `WOLA with sub-delay framesPerBlock handles cross-block warmup norm identically to whole buffer`() {
        val totalFrames = 10
        val vocal = FloatArray(totalFrames * BsLocoRgFrontEnd.BINS * 4) { idx ->
            sin(idx * 0.013).toFloat() * 0.25f
        }
        val wola = StreamingWolaSynthesiser(framesPerBlock = 2)
        val whole = wola.synthesiseWholeForTest(vocal, totalFrames)

        wola.reset()
        val streamed = FloatArray(totalFrames * BsLocoRgFrontEnd.HOP * 2)
        val pop = FloatArray(wola.blockSamples * 2)
        for (b in 0 until (totalFrames / 2)) {
            val chunk = vocal.copyOfRange(
                b * 2 * BsLocoRgFrontEnd.BINS * 4,
                (b + 1) * 2 * BsLocoRgFrontEnd.BINS * 4,
            )
            wola.addBlockAndPop(chunk, pop)
            System.arraycopy(pop, 0, streamed, b * pop.size, pop.size)
        }

        val snr = snrDb(whole.copyOf(streamed.size), streamed)
        assertTrue("Expected cross-block warmup SNR > 130 dB, got $snr dB", snr > 130.0)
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

    private fun snrDb(ref: FloatArray, test: FloatArray): Double {
        var num = 0.0
        var den = 0.0
        for (i in 0 until minOf(ref.size, test.size)) {
            val r = ref[i].toDouble()
            val d = r - test[i].toDouble()
            num += r * r
            den += d * d
        }
        return 10.0 * (ln(num.coerceAtLeast(1e-30)) - ln(den.coerceAtLeast(1e-30))) / ln(10.0)
    }
}
