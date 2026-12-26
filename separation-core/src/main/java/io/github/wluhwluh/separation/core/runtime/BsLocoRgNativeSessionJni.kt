package io.github.wluhwluh.separation.core.runtime

import java.nio.ByteBuffer

internal interface BsLocoRgNativeBridge {
    fun isNativeFp16Supported(): Boolean
    fun create(modelPath: String, numThreads: Int): Long
    fun createFromBuffer(modelBytes: ByteArray, numThreads: Int): Long
    fun configurePairCount(handle: Long, pairCount: Int)
    fun ensurePairCapacity(handle: Long, minPairCount: Int)
    fun runPair(
        handle: Long,
        pairIndex: Int,
        packedIn: FloatArray,
        envIn: FloatArray,
        vocalOut: FloatArray,
    )
    fun resetPairCache(handle: Long, pairIndex: Int)
    fun resetCaches(handle: Long)
    fun getEnvFloatCount(handle: Long): Int
    fun getCacheFloatCount(handle: Long): Int
    fun getExecutionPlanNodes(handle: Long): Int
    fun isFp16InferenceActive(handle: Long): Boolean
    fun destroy(handle: Long)

    // Phase 4 integrated C++ SIMD 44.1 kHz audio DSP + inference methods.
    fun primePairHistory44k(
        handle: Long,
        pairIndex: Int,
        stereoIn: FloatArray,
        inputOffsetFrames: Int,
        frameCount: Int,
    )
    fun primePairHistory44kDirect(
        handle: Long,
        pairIndex: Int,
        stereoIn: ByteBuffer,
        inputOffsetFrames: Int,
        frameCount: Int,
    )
    fun processPairBlock44k(
        handle: Long,
        pairIndex: Int,
        stereoIn: FloatArray,
        vocalOut: FloatArray,
        accompOut: FloatArray?,
    ): Boolean
    fun processPairBlock44kDirect(
        handle: Long,
        pairIndex: Int,
        stereoIn: ByteBuffer,
        vocalOut: ByteBuffer,
        accompOut: ByteBuffer?,
    ): Boolean

    // Phase 4 SIMD rational polyphase Kaiser-sinc resampler methods.
    fun resamplerCreate(inSampleRateHz: Int, outSampleRateHz: Int, channelCount: Int): Long
    fun resamplerReset(resamplerHandle: Long)
    fun resamplerGetHalfTaps(resamplerHandle: Long): Int
    fun resamplerMaxOutputFrames(resamplerHandle: Long, inputFrames: Int): Int
    fun resamplerMaxDrainOutputFrames(resamplerHandle: Long): Int
    fun resamplerProcess(
        resamplerHandle: Long,
        input: FloatArray,
        inputOffsetFrames: Int,
        inputFrames: Int,
        output: FloatArray,
        outputOffsetFrames: Int,
    ): Int
    fun resamplerProcessDirect(
        resamplerHandle: Long,
        input: ByteBuffer,
        inputOffsetFrames: Int,
        inputFrames: Int,
        output: ByteBuffer,
        outputOffsetFrames: Int,
    ): Int
    fun resamplerDrain(
        resamplerHandle: Long,
        output: FloatArray,
        outputOffsetFrames: Int,
    ): Int
    fun resamplerDrainDirect(
        resamplerHandle: Long,
        output: ByteBuffer,
        outputOffsetFrames: Int,
    ): Int
    fun resamplerDestroy(resamplerHandle: Long)
}

/**
 * Native JNI declarations bound to `libbs_locorg_cpu.so`.
 *
 * Why this exact package/class name: `separation-core`'s CMake build sets `BS_LOCORG_JNI_PREFIX`
 * to `Java_io_github_wluhwluh_separation_core_runtime_BsLocoRgNativeSessionJni` and
 * `consumer-rules.pro` keeps this class and its `native` methods across R8 minification.
 */
internal object BsLocoRgNativeSessionJni {
    private const val NATIVE_LIBRARY_NAME = "bs_locorg_cpu"

    private val loadLock = Any()

    @Volatile
    private var libraryLoaded = false

    fun ensureLoaded() {
        if (libraryLoaded) return
        synchronized(loadLock) {
            if (!libraryLoaded) {
                System.loadLibrary(NATIVE_LIBRARY_NAME)
                libraryLoaded = true
            }
        }
    }

    @JvmStatic
    external fun nativeIsNativeFp16Supported(): Boolean

    @JvmStatic
    external fun nativeCreate(modelPath: String, numThreads: Int): Long

    @JvmStatic
    external fun nativeCreateFromBuffer(modelBytes: ByteArray, numThreads: Int): Long

    @JvmStatic
    external fun nativeConfigurePairCount(handle: Long, pairCount: Int)

    @JvmStatic
    external fun nativeEnsurePairCapacity(handle: Long, minPairCount: Int)

    @JvmStatic
    external fun nativeRunPair(
        handle: Long,
        pairIndex: Int,
        packedIn: FloatArray,
        envIn: FloatArray,
        vocalOut: FloatArray,
    )

    @JvmStatic
    external fun nativeResetPairCache(handle: Long, pairIndex: Int)

    @JvmStatic
    external fun nativeResetCaches(handle: Long)

    @JvmStatic
    external fun nativeGetEnvFloatCount(handle: Long): Int

    @JvmStatic
    external fun nativeGetCacheFloatCount(handle: Long): Int

    @JvmStatic
    external fun nativeGetExecutionPlanNodes(handle: Long): Int

    @JvmStatic
    external fun nativeIsFp16InferenceActive(handle: Long): Boolean

    @JvmStatic
    external fun nativeDestroy(handle: Long)

    @JvmStatic
    external fun nativePrimePairHistory44k(
        handle: Long,
        pairIndex: Int,
        stereoIn: FloatArray,
        inputOffsetFrames: Int,
        frameCount: Int,
    )

    @JvmStatic
    external fun nativePrimePairHistory44kDirect(
        handle: Long,
        pairIndex: Int,
        stereoIn: ByteBuffer,
        inputOffsetFrames: Int,
        frameCount: Int,
    )

    @JvmStatic
    external fun nativeProcessPairBlock44k(
        handle: Long,
        pairIndex: Int,
        stereoIn: FloatArray,
        vocalOut: FloatArray,
        accompOut: FloatArray?,
    ): Boolean

    @JvmStatic
    external fun nativeProcessPairBlock44kDirect(
        handle: Long,
        pairIndex: Int,
        stereoIn: ByteBuffer,
        vocalOut: ByteBuffer,
        accompOut: ByteBuffer?,
    ): Boolean

    @JvmStatic
    external fun nativeResamplerCreate(
        inSampleRateHz: Int,
        outSampleRateHz: Int,
        channelCount: Int,
    ): Long

    @JvmStatic
    external fun nativeResamplerReset(resamplerHandle: Long)

    @JvmStatic
    external fun nativeResamplerGetHalfTaps(resamplerHandle: Long): Int

    @JvmStatic
    external fun nativeResamplerMaxOutputFrames(resamplerHandle: Long, inputFrames: Int): Int

    @JvmStatic
    external fun nativeResamplerMaxDrainOutputFrames(resamplerHandle: Long): Int

    @JvmStatic
    external fun nativeResamplerProcess(
        resamplerHandle: Long,
        input: FloatArray,
        inputOffsetFrames: Int,
        inputFrames: Int,
        output: FloatArray,
        outputOffsetFrames: Int,
    ): Int

    @JvmStatic
    external fun nativeResamplerProcessDirect(
        resamplerHandle: Long,
        input: ByteBuffer,
        inputOffsetFrames: Int,
        inputFrames: Int,
        output: ByteBuffer,
        outputOffsetFrames: Int,
    ): Int

    @JvmStatic
    external fun nativeResamplerDrain(
        resamplerHandle: Long,
        output: FloatArray,
        outputOffsetFrames: Int,
    ): Int

    @JvmStatic
    external fun nativeResamplerDrainDirect(
        resamplerHandle: Long,
        output: ByteBuffer,
        outputOffsetFrames: Int,
    ): Int

    @JvmStatic
    external fun nativeResamplerDestroy(resamplerHandle: Long)
}

internal object DefaultBsLocoRgNativeBridge : BsLocoRgNativeBridge {
    override fun isNativeFp16Supported(): Boolean {
        BsLocoRgNativeSessionJni.ensureLoaded()
        return BsLocoRgNativeSessionJni.nativeIsNativeFp16Supported()
    }

    override fun create(modelPath: String, numThreads: Int): Long {
        BsLocoRgNativeSessionJni.ensureLoaded()
        return BsLocoRgNativeSessionJni.nativeCreate(modelPath, numThreads)
    }

    override fun createFromBuffer(modelBytes: ByteArray, numThreads: Int): Long {
        BsLocoRgNativeSessionJni.ensureLoaded()
        return BsLocoRgNativeSessionJni.nativeCreateFromBuffer(modelBytes, numThreads)
    }

    override fun configurePairCount(handle: Long, pairCount: Int) {
        BsLocoRgNativeSessionJni.nativeConfigurePairCount(handle, pairCount)
    }

    override fun ensurePairCapacity(handle: Long, minPairCount: Int) {
        BsLocoRgNativeSessionJni.nativeEnsurePairCapacity(handle, minPairCount)
    }

    override fun runPair(
        handle: Long,
        pairIndex: Int,
        packedIn: FloatArray,
        envIn: FloatArray,
        vocalOut: FloatArray,
    ) {
        BsLocoRgNativeSessionJni.nativeRunPair(handle, pairIndex, packedIn, envIn, vocalOut)
    }

    override fun resetPairCache(handle: Long, pairIndex: Int) {
        BsLocoRgNativeSessionJni.nativeResetPairCache(handle, pairIndex)
    }

    override fun resetCaches(handle: Long) {
        BsLocoRgNativeSessionJni.nativeResetCaches(handle)
    }

    override fun getEnvFloatCount(handle: Long): Int {
        return BsLocoRgNativeSessionJni.nativeGetEnvFloatCount(handle)
    }

    override fun getCacheFloatCount(handle: Long): Int {
        return BsLocoRgNativeSessionJni.nativeGetCacheFloatCount(handle)
    }

    override fun getExecutionPlanNodes(handle: Long): Int {
        return BsLocoRgNativeSessionJni.nativeGetExecutionPlanNodes(handle)
    }

    override fun isFp16InferenceActive(handle: Long): Boolean {
        return BsLocoRgNativeSessionJni.nativeIsFp16InferenceActive(handle)
    }

    override fun destroy(handle: Long) {
        BsLocoRgNativeSessionJni.nativeDestroy(handle)
    }

    override fun primePairHistory44k(
        handle: Long,
        pairIndex: Int,
        stereoIn: FloatArray,
        inputOffsetFrames: Int,
        frameCount: Int,
    ) {
        BsLocoRgNativeSessionJni.nativePrimePairHistory44k(
            handle, pairIndex, stereoIn, inputOffsetFrames, frameCount,
        )
    }

    override fun primePairHistory44kDirect(
        handle: Long,
        pairIndex: Int,
        stereoIn: ByteBuffer,
        inputOffsetFrames: Int,
        frameCount: Int,
    ) {
        BsLocoRgNativeSessionJni.nativePrimePairHistory44kDirect(
            handle, pairIndex, stereoIn, inputOffsetFrames, frameCount,
        )
    }

    override fun processPairBlock44k(
        handle: Long,
        pairIndex: Int,
        stereoIn: FloatArray,
        vocalOut: FloatArray,
        accompOut: FloatArray?,
    ): Boolean {
        return BsLocoRgNativeSessionJni.nativeProcessPairBlock44k(
            handle, pairIndex, stereoIn, vocalOut, accompOut,
        )
    }

    override fun processPairBlock44kDirect(
        handle: Long,
        pairIndex: Int,
        stereoIn: ByteBuffer,
        vocalOut: ByteBuffer,
        accompOut: ByteBuffer?,
    ): Boolean {
        return BsLocoRgNativeSessionJni.nativeProcessPairBlock44kDirect(
            handle, pairIndex, stereoIn, vocalOut, accompOut,
        )
    }

    override fun resamplerCreate(inSampleRateHz: Int, outSampleRateHz: Int, channelCount: Int): Long {
        BsLocoRgNativeSessionJni.ensureLoaded()
        return BsLocoRgNativeSessionJni.nativeResamplerCreate(inSampleRateHz, outSampleRateHz, channelCount)
    }

    override fun resamplerReset(resamplerHandle: Long) {
        BsLocoRgNativeSessionJni.nativeResamplerReset(resamplerHandle)
    }

    override fun resamplerGetHalfTaps(resamplerHandle: Long): Int {
        return BsLocoRgNativeSessionJni.nativeResamplerGetHalfTaps(resamplerHandle)
    }

    override fun resamplerMaxOutputFrames(resamplerHandle: Long, inputFrames: Int): Int {
        return BsLocoRgNativeSessionJni.nativeResamplerMaxOutputFrames(resamplerHandle, inputFrames)
    }

    override fun resamplerMaxDrainOutputFrames(resamplerHandle: Long): Int {
        return BsLocoRgNativeSessionJni.nativeResamplerMaxDrainOutputFrames(resamplerHandle)
    }

    override fun resamplerProcess(
        resamplerHandle: Long,
        input: FloatArray,
        inputOffsetFrames: Int,
        inputFrames: Int,
        output: FloatArray,
        outputOffsetFrames: Int,
    ): Int {
        return BsLocoRgNativeSessionJni.nativeResamplerProcess(
            resamplerHandle, input, inputOffsetFrames, inputFrames, output, outputOffsetFrames,
        )
    }

    override fun resamplerProcessDirect(
        resamplerHandle: Long,
        input: ByteBuffer,
        inputOffsetFrames: Int,
        inputFrames: Int,
        output: ByteBuffer,
        outputOffsetFrames: Int,
    ): Int {
        return BsLocoRgNativeSessionJni.nativeResamplerProcessDirect(
            resamplerHandle, input, inputOffsetFrames, inputFrames, output, outputOffsetFrames,
        )
    }

    override fun resamplerDrain(
        resamplerHandle: Long,
        output: FloatArray,
        outputOffsetFrames: Int,
    ): Int {
        return BsLocoRgNativeSessionJni.nativeResamplerDrain(
            resamplerHandle, output, outputOffsetFrames,
        )
    }

    override fun resamplerDrainDirect(
        resamplerHandle: Long,
        output: ByteBuffer,
        outputOffsetFrames: Int,
    ): Int {
        return BsLocoRgNativeSessionJni.nativeResamplerDrainDirect(
            resamplerHandle, output, outputOffsetFrames,
        )
    }

    override fun resamplerDestroy(resamplerHandle: Long) {
        BsLocoRgNativeSessionJni.nativeResamplerDestroy(resamplerHandle)
    }
}
