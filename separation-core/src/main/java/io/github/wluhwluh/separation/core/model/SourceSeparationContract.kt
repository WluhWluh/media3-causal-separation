package io.github.wluhwluh.separation.core.model

/**
 * Immutable release descriptor supplied by the host application for official model downloads and
 * hash verification.
 *
 * Why no default instance is bundled in the library: the library freezes only the model I/O and
 * streaming DSP contract ([CausalBand5ModelContract]), leaving model distribution provenance,
 * release pinning, and checksums under explicit host control.
 */
data class PinnedReleaseModelSpec(
    val modelId: String,
    val contractId: String,
    val releaseTag: String,
    val assetFileName: String,
    val primaryUrl: String,
    val expectedByteSize: Long,
    val expectedSha256: String,
)

/**
 * Frozen I/O and DSP contract constants for `causal-bs-tfc-tdf-v7` streaming models.
 */
object CausalBand5ModelContract {
    /** Human-readable key identifying the streaming model contract family. */
    const val CONTRACT_KEY = "causal-bs-tfc-tdf-v7"

    /** Canonical identifier from the authoritative contract JSON. */
    const val CONTRACT_ID = "0354b8cf4284a71f3b61c69bb74bec8cb4c60331a9025c6bfd34301f12fd3d2c"

    const val SAMPLE_RATE_HZ = 44_100
    const val CHANNELS_PER_PAIR = 2
    const val FFT_SIZE = 2_048
    const val HOP_SIZE = 512
    const val FRAMES_PER_BLOCK = 8
    const val BLOCK_SAMPLES = HOP_SIZE * FRAMES_PER_BLOCK // 4,096 samples (~92.88 ms)
    const val WOLA_DELAY_SAMPLES = FFT_SIZE - HOP_SIZE   // 1,536 samples (~34.83 ms)
    const val CACHE_FLOAT_COUNT = 221_184
    const val MAX_CACHE_FLOAT_COUNT = 16 * 1024 * 1024   // 64 MiB per slot

    const val INPUT_COUNT = 3
    const val OUTPUT_COUNT = 2
    val INPUT_PACKED_SHAPE = intArrayOf(1, 8, 1_024, 4)
    val INPUT_ENV_SHAPE = intArrayOf(1, 8, 128, 4)
    val INPUT_CACHE_SHAPE = intArrayOf(1, CACHE_FLOAT_COUNT)
    val OUTPUT_VOCAL_SHAPE = intArrayOf(1, 8, 1_024, 4)
    val OUTPUT_CACHE_SHAPE = intArrayOf(1, CACHE_FLOAT_COUNT)
}
