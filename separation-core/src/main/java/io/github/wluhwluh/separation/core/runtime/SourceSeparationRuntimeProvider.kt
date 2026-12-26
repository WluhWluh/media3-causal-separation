package io.github.wluhwluh.separation.core.runtime

import io.github.wluhwluh.separation.core.model.ResolvedModelPayload
import io.github.wluhwluh.separation.core.model.SeparationModelSource
import kotlinx.coroutines.CancellationException
import java.io.File
import java.nio.ByteBuffer

/**
 * Common streaming resampler abstraction implemented by both the native C++ NEON/SSE2 rational
 * polyphase resampler ([NativePolyphaseResampler]) and the pure-Kotlin JVM reference
 * ([io.github.wluhwluh.separation.core.dsp.PolyphaseSincResampler]).
 */
interface StreamingResampler : AutoCloseable {
    val inSampleRateHz: Int
    val outSampleRateHz: Int
    val channelCount: Int
    val halfTaps: Int
    val isBypass: Boolean

    /** True when [processDirect] / [drainDirect] avoid array copies via Direct [ByteBuffer]s. */
    val supportsDirectBuffers: Boolean
        get() = false

    fun reset()

    fun maxOutputFrames(inputFrames: Int): Int

    fun maxDrainOutputFrames(): Int

    fun process(
        input: FloatArray,
        inputFrames: Int,
        output: FloatArray,
        inputOffsetFrames: Int = 0,
        outputOffsetFrames: Int = 0,
    ): Int

    fun drain(
        output: FloatArray,
        outputOffsetFrames: Int = 0,
    ): Int

    fun processDirect(
        input: ByteBuffer,
        inputFrames: Int,
        output: ByteBuffer,
        inputOffsetFrames: Int = 0,
        outputOffsetFrames: Int = 0,
    ): Int {
        throw UnsupportedOperationException("Direct ByteBuffer resampling not supported by this implementation")
    }

    fun drainDirect(
        output: ByteBuffer,
        outputOffsetFrames: Int = 0,
    ): Int {
        throw UnsupportedOperationException("Direct ByteBuffer resampling not supported by this implementation")
    }

    override fun close() = Unit
}

interface SourceSeparationInferenceSession : AutoCloseable {
    val actualCpuThreads: Int

    /**
     * Adjusts the active inference slot pool (`1..24`) without recreating the underlying runtime session.
     * Existing slot caches are cleared when the active slot count changes.
     */
    fun configurePairCount(pairCount: Int)

    /**
     * Grows the inference slot pool to at least [minPairCount] (`1..24`) without clearing existing
     * slots' recurrent caches, allowing concurrent streams to allocate new slots while active slots
     * stay warm.
     */
    fun ensurePairCapacity(minPairCount: Int)

    /** Must be called sequentially on the same worker thread that created this session. */
    fun runPair(
        pairIndex: Int,
        packedInput: FloatArray,
        envInput: FloatArray,
        vocalOutput: FloatArray,
    )

    /** Clears the causal cache (and any native DSP state) of a single slot. */
    fun resetPairCache(pairIndex: Int)

    fun resetCaches()

    override fun close()
}

/**
 * Optional integrated native C++ NEON/SSE2 44.1 kHz audio-block DSP + zero-copy inference fast
 * path implemented by [NativeCpuInferenceSession] and transparently forwarded by
 * [SlicedInferenceSessionView].
 *
 * Pure-JVM fake sessions in desktop unit tests do not need to implement this interface and
 * automatically execute through the pure-Kotlin FP32 reference DSP path.
 */
interface NativeBlockDspSession {
    val supportsNativeBlockDsp: Boolean

    fun primePairHistory44kDirect(
        pairIndex: Int,
        stereoInDirect: ByteBuffer,
        inputOffsetFrames: Int,
        frameCount: Int,
    )

    /**
     * Runs one full `4,096`-frame 44.1 kHz stereo block (STFT + `s_t` + `lr_rel` + BS40 ->
     * XNNPACK zero-copy ping-pong invoke -> Gate-1/2 -> IFFT + WOLA + optional residual).
     *
     * @param accompOutDirect nullable; pass `null` on the resampled vocal-only path to skip
     *   computing an unused 44.1 kHz accompaniment residual.
     * @return `true` if Gate-1 or Gate-2 intercepted and recovered from a non-finite value.
     */
    fun processPairBlock44kDirect(
        pairIndex: Int,
        stereoInDirect: ByteBuffer,
        vocalOutDirect: ByteBuffer,
        accompOutDirect: ByteBuffer?,
    ): Boolean

    fun createNativeResampler(
        inSampleRateHz: Int,
        outSampleRateHz: Int,
        channelCount: Int,
    ): StreamingResampler? = null
}

interface SourceSeparationRuntimeProvider {
    /** Null lets the runtime pick the default CPU thread count. */
    suspend fun createSession(
        modelFile: File,
        numThreads: Int? = null,
    ): Result<SourceSeparationInferenceSession>

    /** Creates a session directly from an in-memory `.tflite` FlatBuffer payload. */
    suspend fun createSession(
        modelBytes: ByteArray,
        numThreads: Int? = null,
    ): Result<SourceSeparationInferenceSession> = Result.failure(
        UnsupportedOperationException("In-memory buffer session creation is not supported by this provider"),
    )

    /** Resolves [modelSource] and creates a session from either an on-disk file or memory buffer. */
    suspend fun createSession(
        modelSource: SeparationModelSource,
        numThreads: Int? = null,
    ): Result<SourceSeparationInferenceSession> {
        val payload = try {
            modelSource.resolve()
        } catch (error: CancellationException) {
            throw error
        } catch (error: Throwable) {
            return Result.failure(error)
        }
        return when (payload) {
            is ResolvedModelPayload.FilePath -> createSession(payload.file, numThreads)
            is ResolvedModelPayload.InMemoryBytes -> createSession(payload.bytes, numThreads)
        }
    }

    fun release() = Unit
}
