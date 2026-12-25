package io.github.wluhwluh.separation.core.model

/**
 * Immutable release descriptor supplied by the host application for official model downloads and
 * hash verification.
 *
 * Why no default instance is bundled in the library: the library freezes only the model I/O and
 * streaming DSP contract ([BsLocoRgModelContract]), leaving model distribution provenance,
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
 * Frozen I/O, operator, and streaming DSP contract constants for `causal-bs-locorg-v2` (`L = 4`
 * lookahead) models exported with `--runtime-preset custom` for `bs-locorg-cpu-runtime`.
 */
object BsLocoRgModelContract {
    /** Human-readable key identifying the streaming model contract family. */
    const val CONTRACT_KEY = "causal-bs-locorg-v2"

    /** Canonical SHA-256 identifier from the authoritative `contract_v2.json`. */
    const val CONTRACT_ID = "6f4866b762361211f919a93a8930eacb32eccac66fcb8d6ddcebebfe7f35a6fb"

    /** Required substring in the TFLite FlatBuffer root `Model.description` field. */
    const val REQUIRED_MODEL_DESCRIPTION = "causal-bs-locorg-v2;la=4"

    const val SAMPLE_RATE_HZ = 44_100
    const val CHANNELS_PER_PAIR = 2
    const val FFT_SIZE = 2_048
    const val HOP_SIZE = 512
    const val FRAMES_PER_BLOCK = 8
    const val BLOCK_SAMPLES = HOP_SIZE * FRAMES_PER_BLOCK                // 4,096 samples (~92.88 ms)
    const val WOLA_DELAY_SAMPLES = FFT_SIZE - HOP_SIZE                   // 1,536 samples (~34.83 ms)
    const val LOOKAHEAD_FRAMES = 4                                       // causal-bs-locorg-v2
    const val LOOKAHEAD_DELAY_SAMPLES = LOOKAHEAD_FRAMES * HOP_SIZE      // 2,048 samples (~46.44 ms)
    const val TOTAL_DELAY_SAMPLES = WOLA_DELAY_SAMPLES + LOOKAHEAD_DELAY_SAMPLES // 3,584 samples (~81.27 ms)
    const val BINS = FFT_SIZE / 2                                        // 1,024 (Nyquist excluded)
    const val SHORT_N_FFT = 256
    const val SHORT_BINS = SHORT_N_FFT / 2                               // 128
    const val ENV_BANDS = 40                                             // BS40_VOCAL_ZONES

    /** Epsilon for FP32 per-frame unit-RMS I/O scaling (`s_t`). */
    const val UNIT_RMS_EPS = 1e-12

    /** Epsilon for FP32 relative transient envelope (`env_mode = "lr_rel"`). */
    const val ENV_REL_EPS = 1e-12

    /** BS40_VOCAL_ZONES bin spans (exact sum = 1,024 STFT bins). */
    val BAND_BINS = intArrayOf(48, 64, 96, 160, 192, 192, 128, 144)

    /** BS40_VOCAL_ZONES band counts (exact sum = 40 env bands). */
    val BAND_POSITIONS = intArrayOf(12, 8, 6, 5, 4, 3, 1, 1)

    /** Default flat recurrent cache length for `Flagship LA4+SS+FO 200kT`. */
    const val CACHE_FLOAT_COUNT = 189_184
    const val MAX_CACHE_FLOAT_COUNT = 16 * 1024 * 1024   // 64 MiB per slot

    const val INPUT_COUNT = 3
    const val OUTPUT_COUNT = 2
    val INPUT_PACKED_SHAPE = intArrayOf(1, 8, 1_024, 4)
    val INPUT_ENV_SHAPE = intArrayOf(1, 8, ENV_BANDS, 4)
    val INPUT_CACHE_SHAPE = intArrayOf(1, CACHE_FLOAT_COUNT)
    val OUTPUT_VOCAL_SHAPE = intArrayOf(1, 8, 1_024, 4)
    val OUTPUT_CACHE_SHAPE = intArrayOf(1, CACHE_FLOAT_COUNT)

    /** TFLite `BuiltinOperator_CUSTOM` enum value. */
    const val BUILTIN_OP_CUSTOM = 32

    const val CUSTOM_OP_MINGRU_SCAN = "BsLocoRGMinGruScan"
    const val CUSTOM_OP_ROPE = "BsLocoRGRope"

    /** Single-partition custom fused ops required by `bs-locorg-cpu-runtime`. */
    val REQUIRED_CUSTOM_OPS: Set<String> = setOf(
        CUSTOM_OP_MINGRU_SCAN,
        CUSTOM_OP_ROPE,
    )

    /**
     * Exact 22 TFLite builtin operator codes whitelisted in `bs-locorg-cpu-runtime`
     * (from `tflite/schema/schema_generated.h`).
     */
    val ALLOWED_BUILTIN_OP_CODES: Set<Int> = setOf(
        0,   // ADD
        2,   // CONCATENATION
        3,   // CONV_2D
        4,   // DEPTHWISE_CONV_2D
        6,   // DEQUANTIZE
        9,   // FULLY_CONNECTED
        14,  // LOGISTIC
        18,  // MUL
        22,  // RESHAPE
        25,  // SOFTMAX
        28,  // TANH
        34,  // PAD
        39,  // TRANSPOSE
        40,  // MEAN
        41,  // SUB
        42,  // DIV
        65,  // SLICE
        76,  // RSQRT
        82,  // REDUCE_MAX
        92,  // SQUARE
        101, // ABS
        126, // BATCH_MATMUL
    )
}
