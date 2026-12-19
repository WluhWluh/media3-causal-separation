package io.github.wluhwluh.separation.core.dsp

import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Precomputed Mixed Radix-4 + optional trailing Radix-2 DIT FFT plan in FP32 precision
 * (twiddles generated in FP64 then rounded to FP32, matching C++ `bs_locorg_dsp.cpp` to >135 dB).
 */
internal class Radix4FftPlanF32(val n: Int) {
    init {
        require(n >= 4 && (n and (n - 1)) == 0) {
            "FFT length must be a power of two >= 4, got $n"
        }
    }

    val bitRev: IntArray = IntArray(n).also { table ->
        val bits = n.countTrailingZeroBits()
        for (i in 0 until n) {
            var v = i
            var r = 0
            for (b in 0 until bits) {
                r = (r shl 1) or (v and 1)
                v = v ushr 1
            }
            table[i] = r
        }
    }

    private val fwdTw: FloatArray
    private val invTw: FloatArray
    private val hasTrailingRadix2: Boolean

    init {
        var total = 0
        var q = 4
        while (4 * q <= n) {
            total += (q - 1) * 6
            q = q shl 2
        }
        hasTrailingRadix2 = (q * 2 == n)
        if (hasTrailingRadix2) {
            total += (q - 1) * 2
        }
        fwdTw = FloatArray(total)
        invTw = FloatArray(total)

        var off = 0
        q = 4
        while (4 * q <= n) {
            val baseAngle = 2.0 * Math.PI / (4 * q)
            for (k in 1 until q) {
                val a1 = baseAngle * k
                val a2 = a1 * 2.0
                val a3 = a1 * 3.0
                val c1 = cos(a1).toFloat(); val s1 = sin(a1).toFloat()
                val c2 = cos(a2).toFloat(); val s2 = sin(a2).toFloat()
                val c3 = cos(a3).toFloat(); val s3 = sin(a3).toFloat()
                fwdTw[off] = c1;     fwdTw[off + 1] = -s1
                fwdTw[off + 2] = c2; fwdTw[off + 3] = -s2
                fwdTw[off + 4] = c3; fwdTw[off + 5] = -s3
                invTw[off] = c1;     invTw[off + 1] = s1
                invTw[off + 2] = c2; invTw[off + 3] = s2
                invTw[off + 4] = c3; invTw[off + 5] = s3
                off += 6
            }
            q = q shl 2
        }
        if (hasTrailingRadix2) {
            val half = n shr 1
            val baseAngle = 2.0 * Math.PI / n
            for (k in 1 until half) {
                val a = baseAngle * k
                val c = cos(a).toFloat(); val s = sin(a).toFloat()
                fwdTw[off] = c; fwdTw[off + 1] = -s
                invTw[off] = c; invTw[off + 1] = s
                off += 2
            }
        }
    }

    fun forwardAfterStage1(re: FloatArray, im: FloatArray) {
        val n = this.n
        val tw = this.fwdTw
        var stageOff = 0
        var q = 4
        while (4 * q <= n) {
            val step = q shl 2
            val q2 = q shl 1
            val q3 = q + q2
            var start = 0
            while (start < n) {
                val z1 = start + q
                val z2 = start + q2
                val z3 = start + q3
                val a0r = re[start]; val a0i = im[start]
                val a1r = re[z1];    val a1i = im[z1]
                val u0r = a0r + a1r; val u0i = a0i + a1i
                val u1r = a0r - a1r; val u1i = a0i - a1i
                val a2r = re[z2];    val a2i = im[z2]
                val a3r = re[z3];    val a3i = im[z3]
                val u2r = a2r + a3r; val u2i = a2i + a3i
                val u3r = a2r - a3r; val u3i = a2i - a3i
                re[start] = u0r + u2r; im[start] = u0i + u2i
                re[z1]    = u1r + u3i; im[z1]    = u1i - u3r
                re[z2]    = u0r - u2r; im[z2]    = u0i - u2i
                re[z3]    = u1r - u3i; im[z3]    = u1i + u3r

                var twOff = stageOff
                var i0 = start + 1
                val limit = start + q
                while (i0 < limit) {
                    val i1 = i0 + q
                    val i2 = i0 + q2
                    val i3 = i0 + q3

                    val w1r = tw[twOff];     val w1i = tw[twOff + 1]
                    val w2r = tw[twOff + 2]; val w2i = tw[twOff + 3]
                    val w3r = tw[twOff + 4]; val w3i = tw[twOff + 5]
                    twOff += 6

                    val br = re[i1]; val bi = im[i1]
                    val bpr = br * w2r - bi * w2i; val bpi = br * w2i + bi * w2r
                    val ar = re[i0]; val ai = im[i0]
                    val t0r = ar + bpr;  val t0i = ai + bpi
                    val t1r = ar - bpr;  val t1i = ai - bpi

                    val cr = re[i2]; val ci = im[i2]
                    val cpr = cr * w1r - ci * w1i; val cpi = cr * w1i + ci * w1r
                    val dr = re[i3]; val di = im[i3]
                    val dpr = dr * w3r - di * w3i; val dpi = dr * w3i + di * w3r
                    val t2r = cpr + dpr; val t2i = cpi + dpi
                    val t3r = cpr - dpr; val t3i = cpi - dpi

                    re[i0] = t0r + t2r; im[i0] = t0i + t2i
                    re[i1] = t1r + t3i; im[i1] = t1i - t3r
                    re[i2] = t0r - t2r; im[i2] = t0i - t2i
                    re[i3] = t1r - t3i; im[i3] = t1i + t3r
                    i0++
                }
                start += step
            }
            stageOff += (q - 1) * 6
            q = step
        }
        if (hasTrailingRadix2) {
            val half = n shr 1
            val r0 = re[0]; val i0v = im[0]
            val rh = re[half]; val ih = im[half]
            re[0] = r0 + rh; im[0] = i0v + ih
            re[half] = r0 - rh; im[half] = i0v - ih

            var twOff = stageOff
            for (k in 1 until half) {
                val j = k + half
                val wr = tw[twOff]; val wi = tw[twOff + 1]
                twOff += 2
                val xr = re[j]; val xi = im[j]
                val vr = xr * wr - xi * wi
                val vi = xr * wi + xi * wr
                val ar = re[k]; val ai = im[k]
                re[k] = ar + vr; im[k] = ai + vi
                re[j] = ar - vr; im[j] = ai - vi
            }
        }
    }

    fun inverseUnscaledAfterStage1(re: FloatArray, im: FloatArray) {
        val n = this.n
        val tw = this.invTw
        var stageOff = 0
        var q = 4
        while (4 * q <= n) {
            val step = q shl 2
            val q2 = q shl 1
            val q3 = q + q2
            var start = 0
            while (start < n) {
                val z1 = start + q
                val z2 = start + q2
                val z3 = start + q3
                val a0r = re[start]; val a0i = im[start]
                val a1r = re[z1];    val a1i = im[z1]
                val u0r = a0r + a1r; val u0i = a0i + a1i
                val u1r = a0r - a1r; val u1i = a0i - a1i
                val a2r = re[z2];    val a2i = im[z2]
                val a3r = re[z3];    val a3i = im[z3]
                val u2r = a2r + a3r; val u2i = a2i + a3i
                val u3r = a2r - a3r; val u3i = a2i - a3i
                re[start] = u0r + u2r; im[start] = u0i + u2i
                re[z1]    = u1r - u3i; im[z1]    = u1i + u3r
                re[z2]    = u0r - u2r; im[z2]    = u0i - u2i
                re[z3]    = u1r + u3i; im[z3]    = u1i - u3r

                var twOff = stageOff
                var i0 = start + 1
                val limit = start + q
                while (i0 < limit) {
                    val i1 = i0 + q
                    val i2 = i0 + q2
                    val i3 = i0 + q3

                    val w1r = tw[twOff];     val w1i = tw[twOff + 1]
                    val w2r = tw[twOff + 2]; val w2i = tw[twOff + 3]
                    val w3r = tw[twOff + 4]; val w3i = tw[twOff + 5]
                    twOff += 6

                    val br = re[i1]; val bi = im[i1]
                    val bpr = br * w2r - bi * w2i; val bpi = br * w2i + bi * w2r
                    val ar = re[i0]; val ai = im[i0]
                    val t0r = ar + bpr;  val t0i = ai + bpi
                    val t1r = ar - bpr;  val t1i = ai - bpi

                    val cr = re[i2]; val ci = im[i2]
                    val cpr = cr * w1r - ci * w1i; val cpi = cr * w1i + ci * w1r
                    val dr = re[i3]; val di = im[i3]
                    val dpr = dr * w3r - di * w3i; val dpi = dr * w3i + di * w3r
                    val t2r = cpr + dpr; val t2i = cpi + dpi
                    val t3r = cpr - dpr; val t3i = cpi - dpi

                    re[i0] = t0r + t2r; im[i0] = t0i + t2i
                    re[i1] = t1r - t3i; im[i1] = t1i + t3r
                    re[i2] = t0r - t2r; im[i2] = t0i - t2i
                    re[i3] = t1r + t3i; im[i3] = t1i - t3r
                    i0++
                }
                start += step
            }
            stageOff += (q - 1) * 6
            q = step
        }
        if (hasTrailingRadix2) {
            val half = n shr 1
            val r0 = re[0]; val i0v = im[0]
            val rh = re[half]; val ih = im[half]
            re[0] = r0 + rh; im[0] = i0v + ih
            re[half] = r0 - rh; im[half] = i0v - ih

            var twOff = stageOff
            for (k in 1 until half) {
                val j = k + half
                val wr = tw[twOff]; val wi = tw[twOff + 1]
                twOff += 2
                val xr = re[j]; val xi = im[j]
                val vr = xr * wr - xi * wi
                val vi = xr * wi + xi * wr
                val ar = re[k]; val ai = im[k]
                re[k] = ar + vr; im[k] = ai + vi
                re[j] = ar - vr; im[j] = ai - vi
            }
        }
    }
}

/**
 * Shared immutable FP32 DSP lookup tables for contract `causal-bs-locorg-v1` (used by the
 * pure-Kotlin JVM reference path in desktop unit tests).
 */
internal object BsLocoRgDspTables {
    const val N_FFT = BsLocoRgModelContract.FFT_SIZE             // 2048
    const val HOP = BsLocoRgModelContract.HOP_SIZE               // 512
    const val WOLA_DELAY = BsLocoRgModelContract.WOLA_DELAY_SAMPLES // 1536
    const val BINS = BsLocoRgModelContract.BINS                  // 1024
    const val SHORT_N_FFT = BsLocoRgModelContract.SHORT_N_FFT    // 256
    const val SHORT_BINS = BsLocoRgModelContract.SHORT_BINS      // 128
    const val ENV_BANDS = BsLocoRgModelContract.ENV_BANDS        // 40

    val longPlan = Radix4FftPlanF32(N_FFT)
    val shortPlan = Radix4FftPlanF32(SHORT_N_FFT)

    /** `sqrt(periodic Hann(2048))` analysis/synthesis window. */
    val sqrtHannWindow = FloatArray(N_FFT) { i ->
        val h = 0.5 - 0.5 * cos(2.0 * Math.PI * i / N_FFT)
        sqrt(maxOf(0.0, h)).toFloat()
    }

    /** `sqrt(periodic Hann(2048)) / 2048` absorbing IFFT normalization. */
    val synthWindowScaled = FloatArray(N_FFT) { i ->
        (sqrtHannWindow[i].toDouble() / N_FFT.toDouble()).toFloat()
    }

    val windowSq = FloatArray(N_FFT) { i ->
        val w = sqrtHannWindow[i]
        w * w
    }

    /** `periodic Hann(256)` short window for zero-lookahead transient envelope. */
    val shortHannWindow = FloatArray(SHORT_N_FFT) { i ->
        (0.5 - 0.5 * cos(2.0 * Math.PI * i / SHORT_N_FFT)).toFloat()
    }

    val longBitRevSrc2 = IntArray(N_FFT) { g -> longPlan.bitRev[g] shl 1 }
    val longBitRevWin = FloatArray(N_FFT) { g -> sqrtHannWindow[longPlan.bitRev[g]] }
    val shortBitRevSrc2 = IntArray(SHORT_N_FFT) { g -> shortPlan.bitRev[g] shl 1 }
    val shortBitRevWin = FloatArray(SHORT_N_FFT) { g -> shortHannWindow[shortPlan.bitRev[g]] }

    val bitRev9 = IntArray(512) { m ->
        var v = m
        var r = 0
        for (b in 0 until 9) {
            r = (r shl 1) or (v and 1)
            v = v ushr 1
        }
        r
    }

    val invWarmupNorm = FloatArray(WOLA_DELAY) { i ->
        var s = 0.0
        var off = i
        while (off >= 0) {
            val w = sqrtHannWindow[off].toDouble()
            s += w * w
            off -= HOP
        }
        (1.0 / maxOf(s, 1e-8)).toFloat()
    }

    val invSteadyNorm = FloatArray(HOP) { k ->
        var s = 0.0
        for (m in 0 until 4) {
            val w = sqrtHannWindow[k + m * HOP].toDouble()
            s += w * w
        }
        (1.0 / s).toFloat()
    }
}
