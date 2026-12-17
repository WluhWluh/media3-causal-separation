package io.github.wluhwluh.separation.core.runtime

import io.github.wluhwluh.separation.core.dsp.AudioFormatGate
import io.github.wluhwluh.separation.core.local.TfliteFlatBufferContractInspector
import io.github.wluhwluh.separation.core.local.TfliteModelCheckResult
import io.github.wluhwluh.separation.core.model.SessionCreationException
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import kotlinx.coroutines.CancellationException
import java.io.File
import java.util.concurrent.atomic.AtomicLong

/**
 * Single-interpreter, multi-slot CPU inference session backed by the native XNNPACK runtime.
 *
 * Maintains a single native XNNPACK interpreter and manages per-slot recurrent cache storage
 * (`1..24` channel-pair slots, dynamic cache length) through the native session handle.
 */
class NativeCpuInferenceSession private constructor(
    override val actualCpuThreads: Int,
    handle: Long,
    private val nativeBridge: BsTfcTdfNativeBridge,
) : SourceSeparationInferenceSession {

    private val nativeHandle = AtomicLong(handle)
    private var currentPairCount: Int = MIN_PAIR_COUNT

    val activePairCount: Int
        get() = currentPairCount

    fun executionPlanNodes(): Int {
        val handle = requireOpenHandle()
        return nativeBridge.getExecutionPlanNodes(handle)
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
        const val MAX_PAIR_COUNT = AudioFormatGate.MAX_CHANNEL_COUNT // 24
        const val PACKED_FLOAT_COUNT = 1 * 8 * 1_024 * 4             // 32,768
        const val ENV_FLOAT_COUNT = 1 * 8 * 128 * 4                  // 4,096
        const val VOCAL_FLOAT_COUNT = 1 * 8 * 1_024 * 4              // 32,768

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

        internal fun create(
            modelFile: File,
            numThreads: Int,
            nativeBridge: BsTfcTdfNativeBridge = DefaultBsTfcTdfNativeBridge,
        ): NativeCpuInferenceSession {
            validateModelContractOrThrow(modelFile)

            val safeThreads = numThreads.coerceAtLeast(1)
            val handle = try {
                nativeBridge.create(modelFile.absolutePath, safeThreads)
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
            )
        }
    }
}
