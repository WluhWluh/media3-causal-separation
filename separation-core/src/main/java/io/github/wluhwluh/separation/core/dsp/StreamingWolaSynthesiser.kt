package io.github.wluhwluh.separation.core.dsp

import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract

/**
 * Pure-Kotlin FP32 bounded-memory, allocation-free streaming WOLA synthesiser matching C++
 * `bs_locorg_dsp.cpp` (used on the JVM reference path in desktop unit tests).
 *
 * Supports optional per-frame `frameScales` (`s_t`) folded linearly into the synthesis window so
 * IFFT operates on unit-RMS normalized spectra without a separate pre-scaling pass.
 */
class StreamingWolaSynthesiser(
    val framesPerBlock: Int = BsLocoRgModelContract.FRAMES_PER_BLOCK,
) {
    init {
        require(framesPerBlock >= 1) { "framesPerBlock must be >= 1, got $framesPerBlock" }
    }

    val blockSamples: Int = framesPerBlock * BsLocoRgDspTables.HOP
    val delaySamples: Int = BsLocoRgDspTables.WOLA_DELAY
    private val spanSamples: Int = blockSamples + delaySamples

    private val acc = FloatArray(spanSamples * 2)
    private val re = FloatArray(BsLocoRgDspTables.N_FFT)
    private val im = FloatArray(BsLocoRgDspTables.N_FFT)
    private var emittedSamples: Long = 0L

    fun reset() {
        acc.fill(0.0f)
        emittedSamples = 0L
    }

    /**
     * Overlap-adds [framesPerBlock] packed vocal frames `(framesPerBlock, 1024, 4)` (optionally
     * scaled per frame by [frameScales]) and writes [blockSamples] finalized interleaved stereo
     * samples into [outInterleaved].
     */
    fun addBlockAndPop(
        vocal: FloatArray,
        outInterleaved: FloatArray,
        frameScales: FloatArray? = null,
    ) {
        val requiredVocalFloats = framesPerBlock * BsLocoRgDspTables.BINS * 4
        require(vocal.size >= requiredVocalFloats) {
            "vocal spectrum too short: need $requiredVocalFloats, got ${vocal.size}"
        }
        require(outInterleaved.size >= blockSamples * 2) {
            "outInterleaved too short: need ${blockSamples * 2}, got ${outInterleaved.size}"
        }
        if (frameScales != null) {
            require(frameScales.size >= framesPerBlock) {
                "frameScales too short: need $framesPerBlock, got ${frameScales.size}"
            }
        }

        val re = this.re
        val im = this.im
        val win = BsLocoRgDspTables.synthWindowScaled
        val plan = BsLocoRgDspTables.longPlan
        val acc = this.acc

        for (local in 0 until framesPerBlock) {
            loadInverseStage1(vocal, local * (BsLocoRgDspTables.BINS * 4))
            plan.inverseUnscaledAfterStage1(re, im)
            val sT = frameScales?.get(local) ?: 1.0f
            var accIdx = (local * BsLocoRgDspTables.HOP) shl 1
            for (i in 0 until BsLocoRgDspTables.N_FFT) {
                val w = win[i] * sT
                acc[accIdx] += re[i] * w
                acc[accIdx + 1] += im[i] * w
                accIdx += 2
            }
        }

        val invS = BsLocoRgDspTables.invSteadyNorm
        if (emittedSamples >= delaySamples) {
            val totalFloats = blockSamples shl 1
            for (idx in 0 until totalFloats) {
                outInterleaved[idx] = acc[idx] * 0.5f
            }
        } else {
            val invW = BsLocoRgDspTables.invWarmupNorm
            val warmRemain = (delaySamples - emittedSamples).toInt()
            val warmCount = minOf(blockSamples, warmRemain)
            val warmStart = emittedSamples.toInt()
            var idx = 0
            for (i in 0 until warmCount) {
                val invD = invW[warmStart + i]
                outInterleaved[idx] = acc[idx] * invD
                outInterleaved[idx + 1] = acc[idx + 1] * invD
                idx += 2
            }
            for (i in warmCount until blockSamples) {
                val invD = invS[i and 511]
                outInterleaved[idx] = acc[idx] * invD
                outInterleaved[idx + 1] = acc[idx + 1] * invD
                idx += 2
            }
        }

        System.arraycopy(acc, blockSamples * 2, acc, 0, delaySamples * 2)
        acc.fill(0.0f, delaySamples * 2, spanSamples * 2)
        emittedSamples += blockSamples
    }

    /** Advances the WOLA overlap tail with zeros (used on Gate-1 non-finite recovery). */
    fun advanceZeroBlock() {
        System.arraycopy(acc, blockSamples * 2, acc, 0, delaySamples * 2)
        acc.fill(0.0f, delaySamples * 2, spanSamples * 2)
        emittedSamples += blockSamples
    }

    private fun loadInverseStage1(vocal: FloatArray, frameBase: Int) {
        val re = this.re
        val im = this.im
        val br9 = BsLocoRgDspTables.bitRev9

        val a0r = vocal[frameBase]
        val a0i = vocal[frameBase + 2]
        val o512 = frameBase + (512 shl 2)
        val lr5 = vocal[o512];     val li5 = vocal[o512 + 1]
        val rr5 = vocal[o512 + 2]; val ri5 = vocal[o512 + 3]
        val t2r0 = lr5 * 2.0f;  val t2i0 = rr5 * 2.0f
        val t3r0 = -ri5 * 2.0f; val t3i0 = li5 * 2.0f
        re[0] = a0r + t2r0; im[0] = a0i + t2i0
        re[1] = a0r - t3i0; im[1] = a0i + t3r0
        re[2] = a0r - t2r0; im[2] = a0i - t2i0
        re[3] = a0r + t3i0; im[3] = a0i - t3r0

        var g = 4
        for (m in 1 until 512) {
            val k0 = br9[m]
            val o0 = frameBase + (k0 shl 2)
            val o1 = frameBase + ((1024 - k0) shl 2)
            val a0rM = vocal[o0] - vocal[o0 + 3]
            val a0iM = vocal[o0 + 1] + vocal[o0 + 2]
            val a1rM = vocal[o1] + vocal[o1 + 3]
            val a1iM = vocal[o1 + 2] - vocal[o1 + 1]
            val t0r = a0rM + a1rM; val t0i = a0iM + a1iM
            val t1r = a0rM - a1rM; val t1i = a0iM - a1iM

            val o2 = frameBase + ((512 + k0) shl 2)
            val o3 = frameBase + ((512 - k0) shl 2)
            val a2rM = vocal[o2] - vocal[o2 + 3]
            val a2iM = vocal[o2 + 1] + vocal[o2 + 2]
            val a3rM = vocal[o3] + vocal[o3 + 3]
            val a3iM = vocal[o3 + 2] - vocal[o3 + 1]
            val t2r = a2rM + a3rM; val t2i = a2iM + a3iM
            val t3r = a2rM - a3rM; val t3i = a2iM - a3iM

            re[g]     = t0r + t2r; im[g]     = t0i + t2i
            re[g + 1] = t1r - t3i; im[g + 1] = t1i + t3r
            re[g + 2] = t0r - t2r; im[g + 2] = t0i - t2i
            re[g + 3] = t1r + t3i; im[g + 3] = t1i - t3r
            g += 4
        }
    }

    /** Whole-buffer synthesis helper kept internal for JVM golden-fixture verification only. */
    internal fun synthesiseWholeForTest(vocal: FloatArray, frameCount: Int): FloatArray {
        require(frameCount >= 1) { "frameCount must be >= 1" }
        val span = (frameCount - 1) * BsLocoRgDspTables.HOP + BsLocoRgDspTables.N_FFT
        val wholeAcc = FloatArray(span * 2)
        val wholeNorm = FloatArray(span)
        val re = this.re
        val im = this.im
        val win = BsLocoRgDspTables.synthWindowScaled
        val wSq = BsLocoRgDspTables.windowSq
        val plan = BsLocoRgDspTables.longPlan

        for (t in 0 until frameCount) {
            loadInverseStage1(vocal, t * (BsLocoRgDspTables.BINS * 4))
            plan.inverseUnscaledAfterStage1(re, im)
            val start = t * BsLocoRgDspTables.HOP
            var accIdx = start shl 1
            for (i in 0 until BsLocoRgDspTables.N_FFT) {
                val w = win[i]
                wholeAcc[accIdx] += re[i] * w
                wholeAcc[accIdx + 1] += im[i] * w
                accIdx += 2
                wholeNorm[start + i] += wSq[i]
            }
        }
        val out = FloatArray(span * 2)
        for (i in 0 until span) {
            val d = wholeNorm[i]
            val invD = if (d > 1e-8f) 1.0f / d else 1e8f
            out[i * 2] = wholeAcc[i * 2] * invD
            out[i * 2 + 1] = wholeAcc[i * 2 + 1] * invD
        }
        return out
    }
}
