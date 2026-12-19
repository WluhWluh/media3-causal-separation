package io.github.wluhwluh.separation.core.dsp

import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import kotlin.math.abs
import kotlin.math.ln1p
import kotlin.math.sqrt

/**
 * Pure-Kotlin FP32 causal STFT + unit-RMS (`s_t`) + `lr_rel` BS40 transient-envelope front end
 * matching `causal-bs-locorg-v1` (and C++ `bs_locorg_dsp.cpp`).
 *
 * Used by the JVM reference path in desktop unit tests; Android production runs directly through
 * the C++ NEON/SSE2 implementation inside `libbs_locorg_cpu.so`.
 */
class BsLocoRgFrontEnd {
    private val longRe = FloatArray(N_FFT)
    private val longIm = FloatArray(N_FFT)
    private val shortRe = FloatArray(SHORT_N_FFT)
    private val shortIm = FloatArray(SHORT_N_FFT)
    private val rawMagFrame = FloatArray(SHORT_BINS * 4)
    private val rawEnvFrame = FloatArray(SHORT_BINS * 4)

    /**
     * Computes `frameCount` frames of unit-RMS normalized `packedNormOut` (`frameCount, 1024, 4`),
     * per-frame `sTOut` (`frameCount`), and BS40 `lr_rel` `alignedEnvOut` (`frameCount, 40, 4`).
     */
    fun analyzeBlockNormalized(
        inBuf: FloatArray,
        packedNormOut: FloatArray,
        alignedEnvOut: FloatArray,
        sTOut: FloatArray,
        startFrame: Int = 0,
        frameCount: Int = FRAMES_PER_BLOCK,
    ) {
        analyzePackedNormalized(inBuf, startFrame, frameCount, packedNormOut, sTOut)
        analyzeAlignedEnv(inBuf, startFrame, frameCount, alignedEnvOut)
    }

    /** Computes unnormalized `(frameCount, 1024, 4)` STFT spectrum (useful for loopback tests). */
    fun analyzePackedRaw(
        waves: FloatArray,
        startFrame: Int,
        frameCount: Int,
        packedOut: FloatArray,
    ) {
        analyzePackedInternal(waves, startFrame, frameCount, packedOut, sTOut = null)
    }

    /** Computes unit-RMS normalized `(frameCount, 1024, 4)` STFT spectrum + per-frame `s_t`. */
    fun analyzePackedNormalized(
        waves: FloatArray,
        startFrame: Int,
        frameCount: Int,
        packedNormOut: FloatArray,
        sTOut: FloatArray,
    ) {
        require(sTOut.size >= frameCount) { "sTOut too short: need $frameCount, got ${sTOut.size}" }
        analyzePackedInternal(waves, startFrame, frameCount, packedNormOut, sTOut)
    }

    private fun analyzePackedInternal(
        waves: FloatArray,
        startFrame: Int,
        frameCount: Int,
        packedOut: FloatArray,
        sTOut: FloatArray?,
    ) {
        require(startFrame >= 0 && frameCount >= 0) { "Invalid frame range: start=$startFrame count=$frameCount" }
        if (frameCount == 0) return
        val requiredSamples = (startFrame + frameCount - 1) * HOP + N_FFT
        require(waves.size >= requiredSamples * 2) {
            "Input stereo buffer too short: need ${requiredSamples * 2} floats, got ${waves.size}"
        }
        require(packedOut.size >= frameCount * BINS * 4) {
            "packedOut too short: need ${frameCount * BINS * 4}, got ${packedOut.size}"
        }

        val re = longRe
        val im = longIm
        val src2 = BsLocoRgDspTables.longBitRevSrc2
        val win = BsLocoRgDspTables.longBitRevWin
        val plan = BsLocoRgDspTables.longPlan

        for (local in 0 until frameCount) {
            val baseSample2 = ((startFrame + local) * HOP) shl 1
            var g = 0
            while (g < N_FFT) {
                val s0 = baseSample2 + src2[g];     val w0 = win[g]
                val a0r = waves[s0] * w0;           val a0i = waves[s0 + 1] * w0
                val s1 = baseSample2 + src2[g + 1]; val w1 = win[g + 1]
                val a1r = waves[s1] * w1;           val a1i = waves[s1 + 1] * w1
                val t0r = a0r + a1r; val t0i = a0i + a1i
                val t1r = a0r - a1r; val t1i = a0i - a1i

                val s2 = baseSample2 + src2[g + 2]; val w2 = win[g + 2]
                val a2r = waves[s2] * w2;           val a2i = waves[s2 + 1] * w2
                val s3 = baseSample2 + src2[g + 3]; val w3 = win[g + 3]
                val a3r = waves[s3] * w3;           val a3i = waves[s3 + 1] * w3
                val t2r = a2r + a3r; val t2i = a2i + a3i
                val t3r = a2r - a3r; val t3i = a2i - a3i

                re[g]     = t0r + t2r; im[g]     = t0i + t2i
                re[g + 1] = t1r + t3i; im[g + 1] = t1i - t3r
                re[g + 2] = t0r - t2r; im[g + 2] = t0i - t2i
                re[g + 3] = t1r - t3i; im[g + 3] = t1i + t3r
                g += 4
            }
            plan.forwardAfterStage1(re, im)

            val frameBase = local * (BINS * 4)
            val l0 = re[0]
            val r0 = im[0]
            packedOut[frameBase]     = l0
            packedOut[frameBase + 1] = 0.0f
            packedOut[frameBase + 2] = r0
            packedOut[frameBase + 3] = 0.0f
            var sumSq = l0.toDouble() * l0 + r0.toDouble() * r0

            var outIdx = frameBase + 4
            for (b in 1 until BINS) {
                val m = N_FFT - b
                val rb = re[b]; val ib = im[b]
                val rm = re[m]; val imv = im[m]
                val lr = (rb + rm) * 0.5f
                val li = (ib - imv) * 0.5f
                val rr = (ib + imv) * 0.5f
                val ri = (rm - rb) * 0.5f
                packedOut[outIdx]     = lr
                packedOut[outIdx + 1] = li
                packedOut[outIdx + 2] = rr
                packedOut[outIdx + 3] = ri
                outIdx += 4
                sumSq += lr.toDouble() * lr + li.toDouble() * li + rr.toDouble() * rr + ri.toDouble() * ri
            }

            if (sTOut != null) {
                val sT = sqrt(sumSq / (BINS * 4).toDouble() + BsLocoRgModelContract.UNIT_RMS_EPS).toFloat()
                sTOut[local] = sT
                val invSt = 1.0f / sT
                for (i in frameBase until frameBase + BINS * 4) {
                    packedOut[i] *= invSt
                }
            }
        }
    }

    /** Computes `lr_rel` BS40-aligned `(frameCount, 40, 4)` transient envelopes into [alignedEnvOut]. */
    fun analyzeAlignedEnv(
        waves: FloatArray,
        startFrame: Int,
        frameCount: Int,
        alignedEnvOut: FloatArray,
    ) {
        require(startFrame >= 0 && frameCount >= 0) { "Invalid frame range: start=$startFrame count=$frameCount" }
        if (frameCount == 0) return
        val requiredSamples = (startFrame + frameCount - 1) * HOP + N_FFT
        require(waves.size >= requiredSamples * 2) {
            "Input stereo buffer too short: need ${requiredSamples * 2} floats, got ${waves.size}"
        }
        require(alignedEnvOut.size >= frameCount * ENV_BANDS * 4) {
            "alignedEnvOut too short: need ${frameCount * ENV_BANDS * 4}, got ${alignedEnvOut.size}"
        }
        for (local in 0 until frameCount) {
            computeEnvFrameLrRel(waves, startFrame + local, rawEnvFrame)
            alignEnvFrameBs40(rawEnvFrame, alignedEnvOut, local * (ENV_BANDS * 4))
        }
    }

    private fun computeEnvFrameLrRel(
        waves: FloatArray,
        frameIndex: Int,
        outRawEnv: FloatArray,
    ) {
        val re = shortRe
        val im = shortIm
        val src2 = BsLocoRgDspTables.shortBitRevSrc2
        val win = BsLocoRgDspTables.shortBitRevWin
        val plan = BsLocoRgDspTables.shortPlan
        val rawMag = rawMagFrame
        val tailStart = frameIndex * HOP + WOLA_DELAY_SAMPLES
        var sumSqMag = 0.0

        for (sub in 0 until 2) {
            val baseSample2 = (tailStart + sub * SHORT_N_FFT) shl 1
            var g = 0
            while (g < SHORT_N_FFT) {
                val s0 = baseSample2 + src2[g];     val w0 = win[g]
                val a0r = waves[s0] * w0;           val a0i = waves[s0 + 1] * w0
                val s1 = baseSample2 + src2[g + 1]; val w1 = win[g + 1]
                val a1r = waves[s1] * w1;           val a1i = waves[s1 + 1] * w1
                val t0r = a0r + a1r; val t0i = a0i + a1i
                val t1r = a0r - a1r; val t1i = a0i - a1i

                val s2 = baseSample2 + src2[g + 2]; val w2 = win[g + 2]
                val a2r = waves[s2] * w2;           val a2i = waves[s2 + 1] * w2
                val s3 = baseSample2 + src2[g + 3]; val w3 = win[g + 3]
                val a3r = waves[s3] * w3;           val a3i = waves[s3 + 1] * w3
                val t2r = a2r + a3r; val t2i = a2i + a3i
                val t3r = a2r - a3r; val t3i = a2i - a3i

                re[g]     = t0r + t2r; im[g]     = t0i + t2i
                re[g + 1] = t1r + t3i; im[g + 1] = t1i - t3r
                re[g + 2] = t0r - t2r; im[g + 2] = t0i - t2i
                re[g + 3] = t1r - t3i; im[g + 3] = t1i + t3r
                g += 4
            }
            plan.forwardAfterStage1(re, im)

            val chL = sub
            val chR = 2 + sub
            val l0 = abs(re[0])
            val r0 = abs(im[0])
            rawMag[chL] = l0
            rawMag[chR] = r0
            sumSqMag += l0.toDouble() * l0 + r0.toDouble() * r0

            for (b in 1 until SHORT_BINS) {
                val m = SHORT_N_FFT - b
                val rb = re[b]; val ib = im[b]
                val rm = re[m]; val imv = im[m]
                val lr = (rb + rm) * 0.5f
                val li = (ib - imv) * 0.5f
                val rr = (ib + imv) * 0.5f
                val ri = (rm - rb) * 0.5f
                val sqL = lr * lr + li * li
                val sqR = rr * rr + ri * ri
                rawMag[b * 4 + chL] = sqrt(sqL)
                rawMag[b * 4 + chR] = sqrt(sqR)
                sumSqMag += sqL.toDouble() + sqR.toDouble()
            }
        }

        val invRt = (1.0 / sqrt(sumSqMag / 512.0 + BsLocoRgModelContract.ENV_REL_EPS)).toFloat()
        for (k in 0 until SHORT_BINS * 4) {
            outRawEnv[k] = ln1p((rawMag[k] * invRt).toDouble()).toFloat()
        }
    }

    /** Exact `BS40_VOCAL_ZONES` mapping: `(128, 4) -> (40, 4)`. */
    internal fun alignEnvFrameBs40(
        src: FloatArray,
        dst: FloatArray,
        dstOffset: Int,
    ) {
        // Zone 0: 6 env bins -> 12 bands (2x repeat).
        for (e in 0 until 6) {
            val s = e * 4
            val d0 = dstOffset + (2 * e) * 4
            val d1 = d0 + 4
            for (c in 0 until 4) {
                val v = src[s + c]
                dst[d0 + c] = v
                dst[d1 + c] = v
            }
        }
        // Zone 1: 8 env bins [6..13] -> 8 bands [12..19] (1:1 copy).
        System.arraycopy(src, 6 * 4, dst, dstOffset + 12 * 4, 8 * 4)

        // Zones 2..7: average pooling.
        var eCursor = 14
        var bCursor = 20
        for (z in POOL_ZONES.indices) {
            val nb = POOL_ZONES[z]
            val pool = POOL_FACTORS[z]
            val invPool = 1.0f / pool.toFloat()
            for (i in 0 until nb) {
                val dBase = dstOffset + bCursor * 4
                var s0 = 0.0f; var s1 = 0.0f; var s2 = 0.0f; var s3 = 0.0f
                for (p in 0 until pool) {
                    val sBase = (eCursor + p) * 4
                    s0 += src[sBase]
                    s1 += src[sBase + 1]
                    s2 += src[sBase + 2]
                    s3 += src[sBase + 3]
                }
                dst[dBase]     = s0 * invPool
                dst[dBase + 1] = s1 * invPool
                dst[dBase + 2] = s2 * invPool
                dst[dBase + 3] = s3 * invPool
                eCursor += pool
                bCursor++
            }
        }
    }

    companion object {
        const val SAMPLE_RATE = BsLocoRgModelContract.SAMPLE_RATE_HZ
        const val N_FFT = BsLocoRgModelContract.FFT_SIZE
        const val HOP = BsLocoRgModelContract.HOP_SIZE
        const val FRAMES_PER_BLOCK = BsLocoRgModelContract.FRAMES_PER_BLOCK
        const val BLOCK_SAMPLES = BsLocoRgModelContract.BLOCK_SAMPLES
        const val WOLA_DELAY_SAMPLES = BsLocoRgModelContract.WOLA_DELAY_SAMPLES
        const val BINS = BsLocoRgModelContract.BINS
        const val SHORT_N_FFT = BsLocoRgModelContract.SHORT_N_FFT
        const val SHORT_BINS = BsLocoRgModelContract.SHORT_BINS
        const val ENV_BANDS = BsLocoRgModelContract.ENV_BANDS

        private val POOL_ZONES = intArrayOf(6, 5, 4, 3, 1, 1)
        private val POOL_FACTORS = intArrayOf(2, 4, 6, 8, 16, 18)
    }
}
