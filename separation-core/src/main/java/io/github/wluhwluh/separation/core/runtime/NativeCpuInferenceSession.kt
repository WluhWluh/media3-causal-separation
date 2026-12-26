package io.github.wluhwluh.separation.core.runtime

import io.github.wluhwluh.separation.core.dsp.AudioFormatGate
import io.github.wluhwluh.separation.core.local.TfliteFlatBufferContractInspector
import io.github.wluhwluh.separation.core.local.TfliteModelCheckResult
import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import io.github.wluhwluh.separation.core.model.SessionCreationException
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import kotlinx.coroutines.CancellationException
import java.io.File
import java.nio.ByteBuffer
import java.util.concurrent.atomic.AtomicLong

/**
 * Native C++ NEON/SSE2 rational polyphase Kaiser-sinc resampler backed by `libbs_locorg_cpu.so`.
 */
internal class NativePolyphaseResampler(
    override val inSampleRateHz: Int,
    override val outSampleRateHz: Int,
    override val channelCount: Int,
    private val nativeBridge: BsLocoRgNativeBridge,
) : StreamingResampler {
    private val nativeHandle = AtomicLong(
        nativeBridge.resamplerCreate(inSampleRateHz, outSampleRateHz, channelCount).also { h ->
            check(h != 0L) {
                "Failed to create native resampler ($inSampleRateHz -> $outSampleRateHz, ch=$channelCount)"
            }
        },
    )

    override val isBypass: Boolean = (inSampleRateHz == outSampleRateHz)
    override val halfTaps: Int = nativeBridge.resamplerGetHalfTaps(nativeHandle.get())
    override val supportsDirectBuffers: Boolean = true

    override fun reset() {
        nativeBridge.resamplerReset(requireOpenHandle())
    }

    override fun maxOutputFrames(inputFrames: Int): Int {
        return nativeBridge.resamplerMaxOutputFrames(requireOpenHandle(), inputFrames)
    }

    override fun maxDrainOutputFrames(): Int {
        return nativeBridge.resamplerMaxDrainOutputFrames(requireOpenHandle())
    }

    override fun process(
        input: FloatArray,
        inputFrames: Int,
        output: FloatArray,
        inputOffsetFrames: Int,
        outputOffsetFrames: Int,
    ): Int {
        return nativeBridge.resamplerProcess(
            resamplerHandle = requireOpenHandle(),
            input = input,
            inputOffsetFrames = inputOffsetFrames,
            inputFrames = inputFrames,
            output = output,
            outputOffsetFrames = outputOffsetFrames,
        )
    }

    override fun drain(output: FloatArray, outputOffsetFrames: Int): Int {
        return nativeBridge.resamplerDrain(
            resamplerHandle = requireOpenHandle(),
            output = output,
            outputOffsetFrames = outputOffsetFrames,
        )
    }

    override fun processDirect(
        input: ByteBuffer,
        inputFrames: Int,
        output: ByteBuffer,
        inputOffsetFrames: Int,
        outputOffsetFrames: Int,
    ): Int {
        return nativeBridge.resamplerProcessDirect(
            resamplerHandle = requireOpenHandle(),
            input = input,
            inputOffsetFrames = inputOffsetFrames,
            inputFrames = inputFrames,
            output = output,
            outputOffsetFrames = outputOffsetFrames,
        )
    }

    override fun drainDirect(output: ByteBuffer, outputOffsetFrames: Int): Int {
        return nativeBridge.resamplerDrainDirect(
            resamplerHandle = requireOpenHandle(),
            output = output,
            outputOffsetFrames = outputOffsetFrames,
        )
    }

    override fun close() {
        val h = nativeHandle.getAndSet(0L)
        if (h != 0L) {
            nativeBridge.resamplerDestroy(h)
        }
    }

    private fun requireOpenHandle(): Long {
        val h = nativeHandle.get()
        check(h != 0L) { "NativePolyphaseResampler is already closed" }
        return h
    }
}

/**
 * Single-interpreter, multi-slot CPU inference session backed by `libbs_locorg_cpu.so`.
 *
 * Maintains a single native XNNPACK interpreter with zero-copy cache ping-pong (`1..24` channel-pair
 * slots) and integrated C++ NEON/SSE2 STFT/WOLA/`lr_rel`/resampler acceleration.
 */
class NativeCpuInferenceSession private constructor(
    override val actualCpuThreads: Int,
    handle: Long,
    private val nativeBridge: BsLocoRgNativeBridge,
    override val supportsNativeBlockDsp: Boolean = true,
) : SourceSeparationInferenceSession, NativeBlockDspSession {

    private val nativeHandle = AtomicLong(handle)
    private var currentPairCount: Int = MIN_PAIR_COUNT

    val activePairCount: Int
        get() = currentPairCount

    fun executionPlanNodes(): Int {
        val handle = requireOpenHandle()
        return nativeBridge.getExecutionPlanNodes(handle)
    }

    fun isFp16InferenceActive(): Boolean {
        val handle = requireOpenHandle()
        return nativeBridge.isFp16InferenceActive(handle)
    }

    fun envFloatCount(): Int {
        val handle = requireOpenHandle()
        return nativeBridge.getEnvFloatCount(handle)
    }

    fun cacheFloatCount(): Int {
        val handle = requireOpenHandle()
        return nativeBridge.getCacheFloatCount(handle)
    }

    override fun configurePairCount(pairCount: Int) {
        val handle = requireOpenHandle()
        require(pairCount in MIN_PAIR_COUNT..MAX_PAIR_COUNT) {
            "pairCount must be in $MIN_PAIR_COUNT..$MAX_PAIR_COUNT, got $pairCount"
        }
        // Keep same-count reconfiguration idempotent without discarding active caches.
        if (pairCount == currentPairCount) return
        nativeBridge.configurePairCount(handle, pairCount)
        currentPairCount = pairCount
    }

    override fun ensurePairCapacity(minPairCount: Int) {
        val handle = requireOpenHandle()
        require(minPairCount in MIN_PAIR_COUNT..MAX_PAIR_COUNT) {
            "minPairCount must be in $MIN_PAIR_COUNT..$MAX_PAIR_COUNT, got $minPairCount"
        }
        if (minPairCount <= currentPairCount) return
        nativeBridge.ensurePairCapacity(handle, minPairCount)
        currentPairCount = minPairCount
    }

    override fun runPair(
        pairIndex: Int,
        packedInput: FloatArray,
        envInput: FloatArray,
        vocalOutput: FloatArray,
    ) {
        val handle = requireOpenHandle()
        require(pairIndex in 0 until currentPairCount) {
            "pairIndex $pairIndex out of active range 0 until $currentPairCount"
        }
        require(packedInput.size == PACKED_FLOAT_COUNT) {
            "packedInput length must be $PACKED_FLOAT_COUNT, got ${packedInput.size}"
        }
        require(envInput.size == ENV_FLOAT_COUNT) {
            "envInput length must be $ENV_FLOAT_COUNT, got ${envInput.size}"
        }
        require(vocalOutput.size >= VOCAL_FLOAT_COUNT) {
            "vocalOutput length must be >= $VOCAL_FLOAT_COUNT, got ${vocalOutput.size}"
        }
        nativeBridge.runPair(handle, pairIndex, packedInput, envInput, vocalOutput)
    }

    override fun primePairHistory44kDirect(
        pairIndex: Int,
        stereoInDirect: ByteBuffer,
        inputOffsetFrames: Int,
        frameCount: Int,
    ) {
        val handle = requireOpenHandle()
        require(pairIndex in 0 until currentPairCount) {
            "pairIndex $pairIndex out of active range 0 until $currentPairCount"
        }
        nativeBridge.primePairHistory44kDirect(
            handle = handle,
            pairIndex = pairIndex,
            stereoIn = stereoInDirect,
            inputOffsetFrames = inputOffsetFrames,
            frameCount = frameCount,
        )
    }

    override fun processPairBlock44kDirect(
        pairIndex: Int,
        stereoInDirect: ByteBuffer,
        vocalOutDirect: ByteBuffer,
        accompOutDirect: ByteBuffer?,
    ): Boolean {
        val handle = requireOpenHandle()
        require(pairIndex in 0 until currentPairCount) {
            "pairIndex $pairIndex out of active range 0 until $currentPairCount"
        }
        return nativeBridge.processPairBlock44kDirect(
            handle = handle,
            pairIndex = pairIndex,
            stereoIn = stereoInDirect,
            vocalOut = vocalOutDirect,
            accompOut = accompOutDirect,
        )
    }

    override fun createNativeResampler(
        inSampleRateHz: Int,
        outSampleRateHz: Int,
        channelCount: Int,
    ): StreamingResampler? {
        if (!supportsNativeBlockDsp) return null
        return NativePolyphaseResampler(
            inSampleRateHz = inSampleRateHz,
            outSampleRateHz = outSampleRateHz,
            channelCount = channelCount,
            nativeBridge = nativeBridge,
        )
    }

    override fun resetPairCache(pairIndex: Int) {
        val handle = requireOpenHandle()
        require(pairIndex in 0 until currentPairCount) {
            "pairIndex $pairIndex out of active range 0 until $currentPairCount"
        }
        nativeBridge.resetPairCache(handle, pairIndex)
    }

    override fun resetCaches() {
        val handle = requireOpenHandle()
        nativeBridge.resetCaches(handle)
    }

    override fun close() {
        val handle = nativeHandle.getAndSet(0L)
        if (handle != 0L) {
            nativeBridge.destroy(handle)
        }
    }

    private fun requireOpenHandle(): Long {
        val handle = nativeHandle.get()
        check(handle != 0L) { "NativeCpuInferenceSession is already closed" }
        return handle
    }

    companion object {
        const val MIN_PAIR_COUNT = 1
        const val MAX_PAIR_COUNT = AudioFormatGate.MAX_CHANNEL_COUNT           // 24
        const val PACKED_FLOAT_COUNT = 1 * 8 * BsLocoRgModelContract.BINS * 4  // 32,768
        const val ENV_FLOAT_COUNT = 1 * 8 * BsLocoRgModelContract.ENV_BANDS * 4 // 1,280
        const val VOCAL_FLOAT_COUNT = 1 * 8 * BsLocoRgModelContract.BINS * 4   // 32,768
        const val MAX_MODEL_BYTES = 64 * 1024 * 1024                           // 64 MiB

        internal fun validateModelContractOrThrow(modelFile: File) {
            when (val check = TfliteFlatBufferContractInspector.inspect(modelFile)) {
                is TfliteModelCheckResult.Compatible -> Unit
                is TfliteModelCheckResult.MissingFile -> throw SessionCreationException(
                    reason = SessionCreationFailureReason.MODEL_FILE_MISSING,
                    message = "Model file does not exist: ${modelFile.path}",
                )

                is TfliteModelCheckResult.InvalidFormat -> throw SessionCreationException(
                    reason = SessionCreationFailureReason.INVALID_TFLITE_FORMAT,
                    message = check.diagnostic,
                )

                is TfliteModelCheckResult.ContractMismatch -> throw SessionCreationException(
                    reason = SessionCreationFailureReason.MODEL_CONTRACT_MISMATCH,
                    message = check.diagnostic,
                )
            }
        }

        internal fun validateModelContractOrThrow(modelBytes: ByteArray) {
            if (modelBytes.size > MAX_MODEL_BYTES) {
                throw SessionCreationException(
                    reason = SessionCreationFailureReason.INVALID_TFLITE_FORMAT,
                    message = "Model payload exceeds $MAX_MODEL_BYTES-byte safety limit (${modelBytes.size} bytes)",
                )
            }
            when (val check = TfliteFlatBufferContractInspector.inspect(modelBytes)) {
                is TfliteModelCheckResult.Compatible -> Unit
                is TfliteModelCheckResult.MissingFile -> throw SessionCreationException(
                    reason = SessionCreationFailureReason.MODEL_FILE_MISSING,
                    message = "In-memory model payload is missing",
                )

                is TfliteModelCheckResult.InvalidFormat -> throw SessionCreationException(
                    reason = SessionCreationFailureReason.INVALID_TFLITE_FORMAT,
                    message = check.diagnostic,
                )

                is TfliteModelCheckResult.ContractMismatch -> throw SessionCreationException(
                    reason = SessionCreationFailureReason.MODEL_CONTRACT_MISMATCH,
                    message = check.diagnostic,
                )
            }
        }

        internal fun create(
            modelFile: File,
            numThreads: Int,
            nativeBridge: BsLocoRgNativeBridge = DefaultBsLocoRgNativeBridge,
            supportsNativeBlockDsp: Boolean = true,
        ): NativeCpuInferenceSession {
            validateModelContractOrThrow(modelFile)
            val safeThreads = numThreads.coerceAtLeast(1)
            return instantiateFromHandle(
                safeThreads = safeThreads,
                nativeBridge = nativeBridge,
                supportsNativeBlockDsp = supportsNativeBlockDsp,
            ) {
                nativeBridge.create(modelFile.absolutePath, safeThreads)
            }
        }

        internal fun createFromBytes(
            modelBytes: ByteArray,
            numThreads: Int,
            nativeBridge: BsLocoRgNativeBridge = DefaultBsLocoRgNativeBridge,
            supportsNativeBlockDsp: Boolean = true,
        ): NativeCpuInferenceSession {
            validateModelContractOrThrow(modelBytes)
            val safeThreads = numThreads.coerceAtLeast(1)
            return instantiateFromHandle(
                safeThreads = safeThreads,
                nativeBridge = nativeBridge,
                supportsNativeBlockDsp = supportsNativeBlockDsp,
            ) {
                nativeBridge.createFromBuffer(modelBytes, safeThreads)
            }
        }

        private inline fun instantiateFromHandle(
            safeThreads: Int,
            nativeBridge: BsLocoRgNativeBridge,
            supportsNativeBlockDsp: Boolean,
            createHandle: () -> Long,
        ): NativeCpuInferenceSession {
            val handle = try {
                createHandle()
            } catch (error: UnsatisfiedLinkError) {
                throw SessionCreationException(
                    reason = SessionCreationFailureReason.RUNTIME_UNAVAILABLE,
                    message = error.message ?: "Native CPU runtime library failed to load",
                    cause = error,
                )
            } catch (error: CancellationException) {
                throw error
            } catch (error: SessionCreationException) {
                throw error
            } catch (error: Throwable) {
                throw SessionCreationException(
                    reason = SessionCreationFailureReason.SESSION_INIT_FAILED,
                    message = error.message ?: "Failed to initialize native CPU session",
                    cause = error,
                )
            }

            if (handle == 0L) {
                throw SessionCreationException(
                    reason = SessionCreationFailureReason.SESSION_INIT_FAILED,
                    message = "Native session creation returned a null handle",
                )
            }

            return NativeCpuInferenceSession(
                actualCpuThreads = safeThreads,
                handle = handle,
                nativeBridge = nativeBridge,
                supportsNativeBlockDsp = supportsNativeBlockDsp,
            )
        }
    }
}
