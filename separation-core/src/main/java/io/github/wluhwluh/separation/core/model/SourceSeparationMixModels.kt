package io.github.wluhwluh.separation.core.model

/**
 * Linear gain pair applied to aligned `(vocal, accomp)` stems before PCM quantization.
 */
data class StemMixGains(
    val vocalGain: Float,
    val accompGain: Float,
)

/**
 * Bidirectional single-slider mix curve mapping `blend in [0f, 1f]` to `(vocalGain, accompGain)`.
 */
object SourceSeparationMixCurve {
    const val PURE_VOCAL_BLEND: Float = 0.0f
    const val DEFAULT_BLEND: Float = 0.5f
    const val PURE_ACCOMP_BLEND: Float = 1.0f

    val UNITY_GAINS: StemMixGains = StemMixGains(vocalGain = 1.0f, accompGain = 1.0f)

    fun sanitizeBlend(blend: Float): Float {
        if (!blend.isFinite()) return DEFAULT_BLEND
        return blend.coerceIn(PURE_VOCAL_BLEND, PURE_ACCOMP_BLEND)
    }

    fun gainsForBlend(blend: Float): StemMixGains {
        val clamped = sanitizeBlend(blend)
        val vocalGain = if (clamped <= DEFAULT_BLEND) {
            1.0f
        } else {
            (2.0f * (1.0f - clamped)).coerceIn(0.0f, 1.0f)
        }
        val accompGain = if (clamped >= DEFAULT_BLEND) {
            1.0f
        } else {
            (2.0f * clamped).coerceIn(0.0f, 1.0f)
        }
        return StemMixGains(vocalGain = vocalGain, accompGain = accompGain)
    }
}
