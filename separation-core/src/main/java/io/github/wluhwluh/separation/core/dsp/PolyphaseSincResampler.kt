package io.github.wluhwluh.separation.core.dsp

import io.github.wluhwluh.separation.core.runtime.StreamingResampler
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Immutable polyphase Kaiser-windowed sinc filter table shared across resampler instances with
 * identical rate/filter parameters.
 *
 * When `outStep <= MAX_EXACT_RATIONAL_OUT_STEP` (`640`, covering all standard PCM rates in
 * `16..192 kHz` <-> `44.1 kHz`), precomputes the exact discrete rational phase rows eliminating
 * inner-loop `alpha` interpolation and dual-row fetches. Falls back to `numPhases + 1` linearly
 * interpolated rows for arbitrary non-rational ratios.
 */
internal class PolyphaseKernelTable private constructor(
    val halfTaps: Int,
    val numTaps: Int,
    val numPhases: Int,
    val exactRational: Boolean,
    val weights: FloatArray,
) {
    companion object {
        const val MAX_EXACT_RATIONAL_OUT_STEP = 640

        fun build(
            inSampleRateHz: Int,
            outSampleRateHz: Int,
            baseHalfTaps: Int,
            numPhases: Int,
            kaiserBeta: Double,
            cutoffScale: Double,
            outStep: Long,
        ): PolyphaseKernelTable {
            val ratio = minOf(1.0, outSampleRateHz.toDouble() / inSampleRateHz.toDouble())
            val halfTaps = ceil(baseHalfTaps.toDouble() / ratio).toInt().coerceAtLeast(1)
            val numTaps = halfTaps * 2 + 1
            val fc = ratio * cutoffScale
            val halfWindow = halfTaps + 0.5
            val invI0Beta = 1.0 / besselI0(kaiserBeta)
            val row = DoubleArray(numTaps)

            if (outStep in 1L..MAX_EXACT_RATIONAL_OUT_STEP.toLong()) {
                val phases = outStep.toInt()
                val weights = FloatArray(phases * numTaps)
                val minRem = -(outStep and 1L.inv())
                val invDenom = 1.0 / (outStep * 2L).toDouble()
                for (p in 0 until phases) {
                    val rem = minRem + p.toLong() * 2L
                    val mu = rem.toDouble() * invDenom
                    fillKaiserRow(mu, halfTaps, numTaps, fc, halfWindow, kaiserBeta, invI0Beta, row, weights, p * numTaps)
                }
                return PolyphaseKernelTable(
                    halfTaps = halfTaps,
                    numTaps = numTaps,
                    numPhases = phases,
                    exactRational = true,
                    weights = weights,
                )
            }

            val weights = FloatArray((numPhases + 1) * numTaps)
            for (p in 0..numPhases) {
                val mu = -0.5 + p.toDouble() / numPhases.toDouble()
                fillKaiserRow(mu, halfTaps, numTaps, fc, halfWindow, kaiserBeta, invI0Beta, row, weights, p * numTaps)
            }
            return PolyphaseKernelTable(
                halfTaps = halfTaps,
                numTaps = numTaps,
                numPhases = numPhases,
                exactRational = false,
                weights = weights,
            )
        }

        private fun fillKaiserRow(
            mu: Double,
            halfTaps: Int,
            numTaps: Int,
            fc: Double,
            halfWindow: Double,
            kaiserBeta: Double,
            invI0Beta: Double,
            row: DoubleArray,
            weights: FloatArray,
            base: Int,
        ) {
            var sum = 0.0
            for (k in 0 until numTaps) {
                val j = k - halfTaps
                val d = mu - j
                val x = d / halfWindow
                val rad = maxOf(0.0, 1.0 - x * x)
                val window = besselI0(kaiserBeta * sqrt(rad)) * invI0Beta
                val sinc = normalizedSinc(fc * d)
                val h = fc * sinc * window
                row[k] = h
                sum += h
            }
            val invSum = if (abs(sum) > 1e-12) 1.0 / sum else 1.0
            for (k in 0 until numTaps) {
                weights[base + k] = (row[k] * invSum).toFloat()
            }
        }

        private fun normalizedSinc(x: Double): Double {
            if (abs(x) < 1e-12) return 1.0
            val px = PI * x
            return sin(px) / px
        }

        private fun besselI0(x: Double): Double {
            val halfX = 0.5 * x
            var sum = 1.0
            var term = 1.0
            for (k in 1..64) {
                val t = halfX / k
                term *= t * t
                sum += term
                if (term <= 1e-16 * sum) break
            }
            return sum
        }
    }
}

/**
 * Pure-Kotlin streaming, zero-phase-bias polyphase Kaiser-windowed sinc resampler for `1..24`
 * channels (matches C++ `bs_locorg_resampler.cpp` exact rational phase table + fallback).
 */
class PolyphaseSincResampler internal constructor(
    override val inSampleRateHz: Int,
    override val outSampleRateHz: Int,
    override val channelCount: Int,
    private val kernel: PolyphaseKernelTable?,
) : StreamingResampler {
    constructor(
        inSampleRateHz: Int,
        outSampleRateHz: Int,
        channelCount: Int,
        baseHalfTaps: Int = DEFAULT_BASE_HALF_TAPS,
        numPhases: Int = DEFAULT_NUM_PHASES,
        kaiserBeta: Double = DEFAULT_KAISER_BETA,
        cutoffScale: Double = DEFAULT_CUTOFF_SCALE,
    ) : this(
        inSampleRateHz = inSampleRateHz,
        outSampleRateHz = outSampleRateHz,
        channelCount = channelCount,
        kernel = if (inSampleRateHz == outSampleRateHz) {
            null
        } else {
            require(inSampleRateHz > 0 && outSampleRateHz > 0) {
                "Sample rates must be positive: in=$inSampleRateHz out=$outSampleRateHz"
            }
            require(baseHalfTaps >= 1) { "baseHalfTaps must be >= 1, got $baseHalfTaps" }
            require(numPhases >= 16) { "numPhases must be >= 16, got $numPhases" }
            require(kaiserBeta >= 0.0) { "kaiserBeta must be >= 0, got $kaiserBeta" }
            require(cutoffScale in 0.1..1.0) { "cutoffScale must be in [0.1, 1.0], got $cutoffScale" }
            val g = gcd(inSampleRateHz.toLong(), outSampleRateHz.toLong())
            PolyphaseKernelTable.build(
                inSampleRateHz = inSampleRateHz,
                outSampleRateHz = outSampleRateHz,
                baseHalfTaps = baseHalfTaps,
                numPhases = numPhases,
                kaiserBeta = kaiserBeta,
                cutoffScale = cutoffScale,
                outStep = outSampleRateHz.toLong() / g,
            )
        },
    )

    init {
        require(inSampleRateHz > 0 && outSampleRateHz > 0) {
            "Sample rates must be positive: in=$inSampleRateHz out=$outSampleRateHz"
        }
        require(channelCount > 0) { "channelCount must be positive, got $channelCount" }
    }

    override val isBypass: Boolean = (inSampleRateHz == outSampleRateHz)
    override val halfTaps: Int = kernel?.halfTaps ?: 0
    val numTaps: Int = kernel?.numTaps ?: 1
    val numPhases: Int = kernel?.numPhases ?: 0
    val isExactRational: Boolean = kernel?.exactRational ?: false

    private val inStep: Long
    private val outStep: Long
    private val stepNum: Long
    private val denom: Long
    private val halfDenom: Long
    private val invDenom: Double

    private var history: FloatArray
    private var bufferedFrames: Int = 0
    private var historyStartIndex: Long = 0L

    private var center: Long = 0L
    private var signedRem: Long = 0L

    var totalInputFrames: Long = 0L
        private set
    var totalOutputFrames: Long = 0L
        private set

    private val channelAcc: FloatArray = if (channelCount >= 3) FloatArray(channelCount) else EMPTY_FLOAT_ARRAY

    init {
        val g = gcd(inSampleRateHz.toLong(), outSampleRateHz.toLong())
        inStep = inSampleRateHz.toLong() / g
        outStep = outSampleRateHz.toLong() / g
        stepNum = inStep * 2L
        denom = outStep * 2L
        halfDenom = outStep
        invDenom = 1.0 / denom.toDouble()

        val initialFrames = if (isBypass) 0 else (numTaps + 256)
        history = FloatArray(initialFrames * channelCount)
        reset()
    }

    override fun reset() {
        center = 0L
        signedRem = 0L
        totalInputFrames = 0L
        totalOutputFrames = 0L
        if (isBypass) {
            bufferedFrames = 0
            historyStartIndex = 0L
        } else {
            history.fill(0.0f, 0, halfTaps * channelCount)
            bufferedFrames = halfTaps
            historyStartIndex = -halfTaps.toLong()
        }
    }

    override fun maxOutputFrames(inputFrames: Int): Int {
        require(inputFrames >= 0) { "inputFrames must be >= 0, got $inputFrames" }
        if (inputFrames == 0) return 0
        if (isBypass) return inputFrames
        return ceil((inputFrames + 2).toDouble() * outSampleRateHz.toDouble() / inSampleRateHz.toDouble()).toInt() + 2
    }

    override fun maxDrainOutputFrames(): Int {
        if (isBypass) return 0
        return ceil((halfTaps + 2).toDouble() * outSampleRateHz.toDouble() / inSampleRateHz.toDouble()).toInt() + 2
    }

    fun expectedTotalOutputFrames(totalInFrames: Long): Long {
        require(totalInFrames >= 0L) { "totalInFrames must be >= 0" }
        if (totalInFrames == 0L) return 0L
        if (isBypass) return totalInFrames
        return (totalInFrames * outSampleRateHz.toLong() + inSampleRateHz.toLong() - 1L) / inSampleRateHz.toLong()
    }

    override fun process(
        input: FloatArray,
        inputFrames: Int,
        output: FloatArray,
        inputOffsetFrames: Int,
        outputOffsetFrames: Int,
    ): Int {
        require(inputFrames >= 0) { "inputFrames must be >= 0, got $inputFrames" }
        require(inputOffsetFrames >= 0 && outputOffsetFrames >= 0) { "Offsets must be >= 0" }
        val ch = channelCount
        require(input.size >= (inputOffsetFrames + inputFrames) * ch) { "input buffer too short" }
        if (inputFrames == 0) return 0

        if (isBypass) {
            require(output.size >= (outputOffsetFrames + inputFrames) * ch) { "output buffer too short" }
            System.arraycopy(
                input,
                inputOffsetFrames * ch,
                output,
                outputOffsetFrames * ch,
                inputFrames * ch,
            )
            totalInputFrames += inputFrames
            totalOutputFrames += inputFrames
            return inputFrames
        }

        ensureHistoryCapacity(bufferedFrames + inputFrames)
        System.arraycopy(
            input,
            inputOffsetFrames * ch,
            history,
            bufferedFrames * ch,
            inputFrames * ch,
        )
        bufferedFrames += inputFrames
        totalInputFrames += inputFrames

        return emitReadyFrames(
            output = output,
            outputOffsetFrames = outputOffsetFrames,
            stopAtEndOfStream = false,
        )
    }

    override fun drain(
        output: FloatArray,
        outputOffsetFrames: Int,
    ): Int {
        require(outputOffsetFrames >= 0) { "outputOffsetFrames must be >= 0" }
        if (isBypass || totalInputFrames == 0L) return 0

        val ch = channelCount
        val padFrames = halfTaps + 1
        ensureHistoryCapacity(bufferedFrames + padFrames)
        history.fill(0.0f, bufferedFrames * ch, (bufferedFrames + padFrames) * ch)
        bufferedFrames += padFrames

        return emitReadyFrames(
            output = output,
            outputOffsetFrames = outputOffsetFrames,
            stopAtEndOfStream = true,
        )
    }

    private fun emitReadyFrames(
        output: FloatArray,
        outputOffsetFrames: Int,
        stopAtEndOfStream: Boolean,
    ): Int {
        val kTable = kernel!!
        val weights = kTable.weights
        val nTaps = kTable.numTaps
        val hTaps = kTable.halfTaps
        val nPhases = kTable.numPhases
        val exactRat = kTable.exactRational
        val ch = channelCount
        val hist = history
        val availableEnd = historyStartIndex + bufferedFrames
        val maxOutFrames = (output.size / ch) - outputOffsetFrames

        var emitted = 0
        var outFloatIdx = outputOffsetFrames * ch

        if (exactRat) {
            while (true) {
                if (stopAtEndOfStream) {
                    if (center > totalInputFrames || (center == totalInputFrames && signedRem >= 0L)) {
                        break
                    }
                }
                if (center + hTaps >= availableEnd) break
                require(emitted < maxOutFrames) {
                    "output buffer too short: capacity $maxOutFrames frames exhausted"
                }

                val baseFrame = (center - hTaps - historyStartIndex).toInt()
                val phaseIdx = ((signedRem + halfDenom) shr 1).toInt()
                val row = phaseIdx * nTaps

                when (ch) {
                    1 -> {
                        var acc = 0.0f
                        var hIdx = baseFrame
                        for (k in 0 until nTaps) {
                            acc += hist[hIdx++] * weights[row + k]
                        }
                        output[outFloatIdx++] = acc
                    }
                    2 -> {
                        var accL = 0.0f
                        var accR = 0.0f
                        var hIdx = baseFrame shl 1
                        for (k in 0 until nTaps) {
                            val w = weights[row + k]
                            accL += hist[hIdx] * w
                            accR += hist[hIdx + 1] * w
                            hIdx += 2
                        }
                        output[outFloatIdx] = accL
                        output[outFloatIdx + 1] = accR
                        outFloatIdx += 2
                    }
                    else -> {
                        val acc = channelAcc
                        acc.fill(0.0f)
                        var hIdx = baseFrame * ch
                        for (k in 0 until nTaps) {
                            val w = weights[row + k]
                            for (c in 0 until ch) {
                                acc[c] += hist[hIdx + c] * w
                            }
                            hIdx += ch
                        }
                        System.arraycopy(acc, 0, output, outFloatIdx, ch)
                        outFloatIdx += ch
                    }
                }

                signedRem += stepNum
                if (signedRem >= halfDenom) {
                    val carry = (signedRem + halfDenom) / denom
                    center += carry
                    signedRem -= carry * denom
                }
                emitted++
            }
        } else {
            while (true) {
                if (stopAtEndOfStream) {
                    if (center > totalInputFrames || (center == totalInputFrames && signedRem >= 0L)) {
                        break
                    }
                }
                if (center + hTaps >= availableEnd) break
                require(emitted < maxOutFrames) {
                    "output buffer too short: capacity $maxOutFrames frames exhausted"
                }

                val baseFrame = (center - hTaps - historyStartIndex).toInt()
                val phasePos = (signedRem.toDouble() * invDenom + 0.5) * nPhases
                val p0 = phasePos.toInt().coerceIn(0, nPhases - 1)
                val alpha = (phasePos - p0).toFloat()
                val row0 = p0 * nTaps
                val row1 = row0 + nTaps

                when (ch) {
                    1 -> {
                        var acc = 0.0f
                        var hIdx = baseFrame
                        for (k in 0 until nTaps) {
                            val w0 = weights[row0 + k]
                            val w = w0 + alpha * (weights[row1 + k] - w0)
                            acc += hist[hIdx++] * w
                        }
                        output[outFloatIdx++] = acc
                    }
                    2 -> {
                        var accL = 0.0f
                        var accR = 0.0f
                        var hIdx = baseFrame shl 1
                        for (k in 0 until nTaps) {
                            val w0 = weights[row0 + k]
                            val w = w0 + alpha * (weights[row1 + k] - w0)
                            accL += hist[hIdx] * w
                            accR += hist[hIdx + 1] * w
                            hIdx += 2
                        }
                        output[outFloatIdx] = accL
                        output[outFloatIdx + 1] = accR
                        outFloatIdx += 2
                    }
                    else -> {
                        val acc = channelAcc
                        acc.fill(0.0f)
                        var hIdx = baseFrame * ch
                        for (k in 0 until nTaps) {
                            val w0 = weights[row0 + k]
                            val w = w0 + alpha * (weights[row1 + k] - w0)
                            for (c in 0 until ch) {
                                acc[c] += hist[hIdx + c] * w
                            }
                            hIdx += ch
                        }
                        System.arraycopy(acc, 0, output, outFloatIdx, ch)
                        outFloatIdx += ch
                    }
                }

                signedRem += stepNum
                if (signedRem >= halfDenom) {
                    val carry = (signedRem + halfDenom) / denom
                    center += carry
                    signedRem -= carry * denom
                }
                emitted++
            }
        }

        totalOutputFrames += emitted

        val drop = (center - hTaps - historyStartIndex).toInt().coerceIn(0, bufferedFrames)
        if (drop > 0) {
            val keep = bufferedFrames - drop
            if (keep > 0) {
                System.arraycopy(hist, drop * ch, hist, 0, keep * ch)
            }
            bufferedFrames = keep
            historyStartIndex += drop
        }
        return emitted
    }

    private fun ensureHistoryCapacity(requiredFrames: Int) {
        val requiredFloats = requiredFrames * channelCount
        if (history.size >= requiredFloats) return
        var newFrames = maxOf(requiredFrames, history.size / channelCount * 2)
        if (newFrames < requiredFrames) newFrames = requiredFrames
        val grown = FloatArray(newFrames * channelCount)
        if (bufferedFrames > 0) {
            System.arraycopy(history, 0, grown, 0, bufferedFrames * channelCount)
        }
        history = grown
    }

    companion object {
        const val DEFAULT_BASE_HALF_TAPS = 16
        const val DEFAULT_NUM_PHASES = 256
        const val DEFAULT_KAISER_BETA = 6.8
        const val DEFAULT_CUTOFF_SCALE = 0.95

        private val EMPTY_FLOAT_ARRAY = FloatArray(0)

        fun createShared(
            inSampleRateHz: Int,
            outSampleRateHz: Int,
            channelCount: Int,
            count: Int,
            baseHalfTaps: Int = DEFAULT_BASE_HALF_TAPS,
            numPhases: Int = DEFAULT_NUM_PHASES,
            kaiserBeta: Double = DEFAULT_KAISER_BETA,
            cutoffScale: Double = DEFAULT_CUTOFF_SCALE,
        ): Array<PolyphaseSincResampler> {
            require(count >= 1) { "count must be >= 1, got $count" }
            val sharedKernel = if (inSampleRateHz == outSampleRateHz) {
                null
            } else {
                val g = gcd(inSampleRateHz.toLong(), outSampleRateHz.toLong())
                PolyphaseKernelTable.build(
                    inSampleRateHz = inSampleRateHz,
                    outSampleRateHz = outSampleRateHz,
                    baseHalfTaps = baseHalfTaps,
                    numPhases = numPhases,
                    kaiserBeta = kaiserBeta,
                    cutoffScale = cutoffScale,
                    outStep = outSampleRateHz.toLong() / g,
                )
            }
            return Array(count) {
                PolyphaseSincResampler(
                    inSampleRateHz = inSampleRateHz,
                    outSampleRateHz = outSampleRateHz,
                    channelCount = channelCount,
                    kernel = sharedKernel,
                )
            }
        }

        private fun gcd(a: Long, b: Long): Long {
            var x = abs(a)
            var y = abs(b)
            while (y != 0L) {
                val t = x % y
                x = y
                y = t
            }
            return if (x == 0L) 1L else x
        }
    }
}
