package io.github.wluhwluh.separation.media3.playback

import io.github.wluhwluh.separation.core.dsp.PcmFloatConverter
import io.github.wluhwluh.separation.core.model.PcmEncoding
import io.github.wluhwluh.separation.core.model.SeparationAudioFormat
import io.github.wluhwluh.separation.core.model.SourceSeparationMixCurve
import io.github.wluhwluh.separation.core.model.StemMixGains
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * Zero-allocation real-time stem mixer applying a short anti-zipper gain ramp (~5 ms) and
 * quantizing back to the stream's original PCM bit depth.
 *
 * In steady state (`remainingRampFrames == 0`), `PCM_16BIT` and `PCM_FLOAT` outputs execute a
 * single-pass fused `mix + sanitize + quantize` directly into `destPcm`, skipping intermediate
 * `mixScratch` traffic completely.
 */
internal class StemGainRampMixer(
    private val rampDurationMs: Double = DEFAULT_RAMP_DURATION_MS,
) {
    init {
        require(rampDurationMs >= 0.0 && rampDurationMs.isFinite()) {
            "rampDurationMs must be finite and >= 0, got $rampDurationMs"
        }
    }

    private var activeFormat: SeparationAudioFormat? = null
    private var rampFrames: Int = 1

    private var currentVocalGain: Float = 1.0f
    private var currentAccompGain: Float = 1.0f
    private var targetVocalGain: Float = 1.0f
    private var targetAccompGain: Float = 1.0f
    private var vocalStepPerFrame: Float = 0.0f
    private var accompStepPerFrame: Float = 0.0f
    private var remainingRampFrames: Int = 0

    private var mixScratch: FloatArray = EMPTY_FLOATS

    val currentGains: StemMixGains
        get() = StemMixGains(currentVocalGain, currentAccompGain)

    val targetGains: StemMixGains
        get() = StemMixGains(targetVocalGain, targetAccompGain)

    val isRamping: Boolean
        get() = remainingRampFrames > 0

    /** Configures format-dependent ramp length and snaps gains immediately to [initialGains]. */
    fun configure(
        format: SeparationAudioFormat,
        initialGains: StemMixGains = SourceSeparationMixCurve.UNITY_GAINS,
    ) {
        activeFormat = format
        rampFrames = if (rampDurationMs <= 0.0) {
            0
        } else {
            maxOf(1, (format.sampleRateHz.toDouble() * rampDurationMs / 1_000.0).roundToInt())
        }
        snapToGains(initialGains)
    }

    /** Immediately snaps current and target gains without ramping (used on flush / new track). */
    fun snapToGains(gains: StemMixGains) {
        val v = sanitizeGain(gains.vocalGain)
        val a = sanitizeGain(gains.accompGain)
        currentVocalGain = v
        currentAccompGain = a
        targetVocalGain = v
        targetAccompGain = a
        vocalStepPerFrame = 0.0f
        accompStepPerFrame = 0.0f
        remainingRampFrames = 0
    }

    /** Schedules a smooth ~5 ms linear ramp from the current gains to [gains]. */
    fun setTargetGains(gains: StemMixGains) {
        val newV = sanitizeGain(gains.vocalGain)
        val newA = sanitizeGain(gains.accompGain)
        if (abs(newV - targetVocalGain) <= GAIN_EPSILON && abs(newA - targetAccompGain) <= GAIN_EPSILON) {
            return
        }
        targetVocalGain = newV
        targetAccompGain = newA
        if (rampFrames <= 0 ||
            (abs(newV - currentVocalGain) <= GAIN_EPSILON && abs(newA - currentAccompGain) <= GAIN_EPSILON)
        ) {
            currentVocalGain = newV
            currentAccompGain = newA
            vocalStepPerFrame = 0.0f
            accompStepPerFrame = 0.0f
            remainingRampFrames = 0
            return
        }
        remainingRampFrames = rampFrames
        vocalStepPerFrame = (newV - currentVocalGain) / rampFrames.toFloat()
        accompStepPerFrame = (newA - currentAccompGain) / rampFrames.toFloat()
    }

    /** Mixes [frameCount] interleaved frames into [destMixed] without allocating. */
    fun mixToFloat(
        vocalInterleaved: FloatArray,
        accompInterleaved: FloatArray,
        frameCount: Int,
        destMixed: FloatArray,
        srcOffsetFrames: Int = 0,
        destOffsetFrames: Int = 0,
    ) {
        val format = checkNotNull(activeFormat) { "StemGainRampMixer not configured" }
        if (frameCount <= 0) return
        val ch = format.channelCount
        val srcStart = srcOffsetFrames * ch
        val dstStart = destOffsetFrames * ch
        val totalSamples = frameCount * ch
        require(srcOffsetFrames >= 0 && srcStart + totalSamples <= vocalInterleaved.size && srcStart + totalSamples <= accompInterleaved.size) {
            "Stem input bounds exceeded: srcOffsetFrames=$srcOffsetFrames, frameCount=$frameCount, ch=$ch"
        }
        require(destOffsetFrames >= 0 && dstStart + totalSamples <= destMixed.size) {
            "destMixed bounds exceeded: destOffsetFrames=$destOffsetFrames, frameCount=$frameCount, ch=$ch"
        }

        var s = srcStart
        var d = dstStart
        var framesLeft = frameCount

        if (remainingRampFrames > 0) {
            val rampCount = minOf(framesLeft, remainingRampFrames)
            for (f in 0 until rampCount) {
                remainingRampFrames--
                if (remainingRampFrames == 0) {
                    currentVocalGain = targetVocalGain
                    currentAccompGain = targetAccompGain
                } else {
                    currentVocalGain += vocalStepPerFrame
                    currentAccompGain += accompStepPerFrame
                }
                val vg = currentVocalGain
                val ag = currentAccompGain
                for (c in 0 until ch) {
                    destMixed[d++] = vocalInterleaved[s] * vg + accompInterleaved[s] * ag
                    s++
                }
            }
            framesLeft -= rampCount
        }

        if (framesLeft > 0) {
            val vg = currentVocalGain
            val ag = currentAccompGain
            val end = s + framesLeft * ch
            while (s < end) {
                destMixed[d++] = vocalInterleaved[s] * vg + accompInterleaved[s] * ag
                s++
            }
        }
    }

    /**
     * Mixes [frameCount] interleaved frames and quantizes them into [destPcm] in the configured
     * stream's original PCM bit depth, advancing [destPcm]'s position while preserving its
     * [ByteOrder].
     */
    fun mixToPcm(
        vocalInterleaved: FloatArray,
        accompInterleaved: FloatArray,
        frameCount: Int,
        destPcm: ByteBuffer,
        srcOffsetFrames: Int = 0,
    ) {
        val format = checkNotNull(activeFormat) { "StemGainRampMixer not configured" }
        if (frameCount <= 0) return

        // Steady-state single-pass fused mix + quantize for the two dominant Media3 PCM encodings.
        if (remainingRampFrames == 0) {
            when (format.encoding) {
                PcmEncoding.PCM_16BIT -> {
                    mixSteadyToPcm16Le(
                        vocalInterleaved = vocalInterleaved,
                        accompInterleaved = accompInterleaved,
                        frameCount = frameCount,
                        channelCount = format.channelCount,
                        srcOffsetFrames = srcOffsetFrames,
                        destPcm = destPcm,
                    )
                    return
                }

                PcmEncoding.PCM_FLOAT -> {
                    mixSteadyToPcmFloatLe(
                        vocalInterleaved = vocalInterleaved,
                        accompInterleaved = accompInterleaved,
                        frameCount = frameCount,
                        channelCount = format.channelCount,
                        srcOffsetFrames = srcOffsetFrames,
                        destPcm = destPcm,
                    )
                    return
                }

                else -> Unit
            }
        }

        val requiredFloats = frameCount * format.channelCount
        if (mixScratch.size < requiredFloats) {
            mixScratch = FloatArray(requiredFloats)
        }
        mixToFloat(
            vocalInterleaved = vocalInterleaved,
            accompInterleaved = accompInterleaved,
            frameCount = frameCount,
            destMixed = mixScratch,
            srcOffsetFrames = srcOffsetFrames,
            destOffsetFrames = 0,
        )
        PcmFloatConverter.floatToPcm(
            source = mixScratch,
            sourceOffset = 0,
            dest = destPcm,
            frameCount = frameCount,
            channelCount = format.channelCount,
            encoding = format.encoding,
        )
    }

    private fun mixSteadyToPcm16Le(
        vocalInterleaved: FloatArray,
        accompInterleaved: FloatArray,
        frameCount: Int,
        channelCount: Int,
        srcOffsetFrames: Int,
        destPcm: ByteBuffer,
    ) {
        val srcStart = srcOffsetFrames * channelCount
        val totalSamples = frameCount * channelCount
        val totalBytes = totalSamples * 2
        require(srcOffsetFrames >= 0 && srcStart + totalSamples <= vocalInterleaved.size && srcStart + totalSamples <= accompInterleaved.size) {
            "Stem input bounds exceeded: srcOffsetFrames=$srcOffsetFrames, frameCount=$frameCount, ch=$channelCount"
        }
        require(destPcm.remaining() >= totalBytes) {
            "Insufficient dest bytes: remaining=${destPcm.remaining()}, required=$totalBytes"
        }

        val vg = currentVocalGain
        val ag = currentAccompGain
        val startPos = destPcm.position()
        val origOrder = destPcm.order()
        var s = srcStart
        val end = srcStart + totalSamples
        var pos = startPos

        if (origOrder === ByteOrder.LITTLE_ENDIAN) {
            while (s < end) {
                val mixed = vocalInterleaved[s] * vg + accompInterleaved[s] * ag
                val sanitized = if (mixed.isFinite()) mixed else 0.0f
                val q = (sanitized * SCALE_16).roundToInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                destPcm.putShort(pos, q.toShort())
                pos += 2
                s++
            }
        } else {
            destPcm.order(ByteOrder.LITTLE_ENDIAN)
            try {
                while (s < end) {
                    val mixed = vocalInterleaved[s] * vg + accompInterleaved[s] * ag
                    val sanitized = if (mixed.isFinite()) mixed else 0.0f
                    val q = (sanitized * SCALE_16).roundToInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
                    destPcm.putShort(pos, q.toShort())
                    pos += 2
                    s++
                }
            } finally {
                destPcm.order(origOrder)
            }
        }
        destPcm.position(startPos + totalBytes)
    }

    private fun mixSteadyToPcmFloatLe(
        vocalInterleaved: FloatArray,
        accompInterleaved: FloatArray,
        frameCount: Int,
        channelCount: Int,
        srcOffsetFrames: Int,
        destPcm: ByteBuffer,
    ) {
        val srcStart = srcOffsetFrames * channelCount
        val totalSamples = frameCount * channelCount
        val totalBytes = totalSamples * 4
        require(srcOffsetFrames >= 0 && srcStart + totalSamples <= vocalInterleaved.size && srcStart + totalSamples <= accompInterleaved.size) {
            "Stem input bounds exceeded: srcOffsetFrames=$srcOffsetFrames, frameCount=$frameCount, ch=$channelCount"
        }
        require(destPcm.remaining() >= totalBytes) {
            "Insufficient dest bytes: remaining=${destPcm.remaining()}, required=$totalBytes"
        }

        val vg = currentVocalGain
        val ag = currentAccompGain
        val startPos = destPcm.position()
        val origOrder = destPcm.order()
        var s = srcStart
        val end = srcStart + totalSamples
        var pos = startPos

        if (origOrder === ByteOrder.LITTLE_ENDIAN) {
            while (s < end) {
                val mixed = vocalInterleaved[s] * vg + accompInterleaved[s] * ag
                destPcm.putFloat(pos, if (mixed.isFinite()) mixed else 0.0f)
                pos += 4
                s++
            }
        } else {
            destPcm.order(ByteOrder.LITTLE_ENDIAN)
            try {
                while (s < end) {
                    val mixed = vocalInterleaved[s] * vg + accompInterleaved[s] * ag
                    destPcm.putFloat(pos, if (mixed.isFinite()) mixed else 0.0f)
                    pos += 4
                    s++
                }
            } finally {
                destPcm.order(origOrder)
            }
        }
        destPcm.position(startPos + totalBytes)
    }

    companion object {
        const val DEFAULT_RAMP_DURATION_MS: Double = 5.0
        private const val GAIN_EPSILON: Float = 1e-6f
        private const val SCALE_16: Float = 32_768.0f
        private val EMPTY_FLOATS = FloatArray(0)

        private fun sanitizeGain(value: Float): Float {
            if (!value.isFinite()) return 1.0f
            return value.coerceIn(0.0f, 1.0f)
        }
    }
}
