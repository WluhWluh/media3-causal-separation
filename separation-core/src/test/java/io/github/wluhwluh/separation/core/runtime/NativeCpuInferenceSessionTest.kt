package io.github.wluhwluh.separation.core.runtime

import io.github.wluhwluh.separation.core.dsp.AudioFormatValidationResult
import io.github.wluhwluh.separation.core.dsp.CausalStreamingSeparationEngine
import io.github.wluhwluh.separation.core.dsp.PolyphaseSincResampler
import io.github.wluhwluh.separation.core.dsp.StemOutputConsumer
import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import io.github.wluhwluh.separation.core.model.PcmEncoding
import io.github.wluhwluh.separation.core.model.SeparationAudioFormat
import io.github.wluhwluh.separation.core.model.SeparationModelSource
import io.github.wluhwluh.separation.core.model.SessionCreationException
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import kotlinx.coroutines.runBlocking
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.file.Files
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin

class NativeCpuInferenceSessionTest {

    private val testDir = Files.createTempDirectory("bs-locorg-cpu-session-test").toFile()

    @After
    fun cleanup() {
        testDir.deleteRecursively()
    }

    private class FakeNativeBridge(
        private val createError: Throwable? = null,
        private val returnNullHandle: Boolean = false,
        private val executionNodes: Int = 25,
        private val fp16Active: Boolean = true,
    ) : BsLocoRgNativeBridge {
        private class SlotState(
            var acc: Float = 0f,
            val delayBuf: FloatArray = FloatArray(BsLocoRgModelContract.TOTAL_DELAY_SAMPLES * 2),
        )

        var createCalls = 0
        var createFromBufferCalls = 0
        var lastModelPath: String? = null
        var lastModelBytesSize: Int = -1
        var lastNumThreads: Int = -1
        var lastCreateThread: Thread? = null
        val configureHistory = mutableListOf<Int>()
        val ensureCapacityHistory = mutableListOf<Int>()
        var primeDirectCalls = 0
        var processDirectCalls = 0
        var processDirectNullAccompCalls = 0
        var resamplerCreateCalls = 0
        var resamplerDestroyCalls = 0
        var resamplerProcessDirectCalls = 0
        var resamplerDrainDirectCalls = 0
        var destroyCalls = 0

        private var nextHandle = 100L
        private var nextResamplerHandle = 10_000L
        private val openHandles = mutableMapOf<Long, MutableList<SlotState>>()
        private val openResamplers = mutableMapOf<Long, PolyphaseSincResampler>()

        override fun isNativeFp16Supported(): Boolean = fp16Active

        override fun create(modelPath: String, numThreads: Int): Long {
            createCalls++
            lastModelPath = modelPath
            lastNumThreads = numThreads
            lastCreateThread = Thread.currentThread()
            createError?.let { throw it }
            if (returnNullHandle) return 0L
            val handle = nextHandle++
            openHandles[handle] = MutableList(1) { SlotState() }
            return handle
        }

        override fun createFromBuffer(modelBytes: ByteArray, numThreads: Int): Long {
            createFromBufferCalls++
            lastModelBytesSize = modelBytes.size
            lastNumThreads = numThreads
            lastCreateThread = Thread.currentThread()
            createError?.let { throw it }
            if (returnNullHandle) return 0L
            val handle = nextHandle++
            openHandles[handle] = MutableList(1) { SlotState() }
            return handle
        }

        override fun configurePairCount(handle: Long, pairCount: Int) {
            val slots = requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            configureHistory += pairCount
            slots.clear()
            repeat(pairCount) { slots.add(SlotState()) }
        }

        override fun ensurePairCapacity(handle: Long, minPairCount: Int) {
            val slots = requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            ensureCapacityHistory += minPairCount
            while (slots.size < minPairCount) {
                slots.add(SlotState())
            }
        }

        override fun runPair(
            handle: Long,
            pairIndex: Int,
            packedIn: FloatArray,
            envIn: FloatArray,
            vocalOut: FloatArray,
        ) {
            val slots = requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            val state = slots[pairIndex]
            state.acc += packedIn[0] + envIn[0] * 0.01f
            vocalOut[0] = state.acc
        }

        override fun resetPairCache(handle: Long, pairIndex: Int) {
            val slots = requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            slots[pairIndex].acc = 0f
            slots[pairIndex].delayBuf.fill(0f)
        }

        override fun resetCaches(handle: Long) {
            val slots = requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            slots.forEach {
                it.acc = 0f
                it.delayBuf.fill(0f)
            }
        }

        override fun getEnvFloatCount(handle: Long): Int {
            requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            return NativeCpuInferenceSession.ENV_FLOAT_COUNT
        }

        override fun getCacheFloatCount(handle: Long): Int {
            requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            return BsLocoRgModelContract.CACHE_FLOAT_COUNT
        }

        override fun getExecutionPlanNodes(handle: Long): Int {
            requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            return executionNodes
        }

        override fun isFp16InferenceActive(handle: Long): Boolean {
            requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            return fp16Active
        }

        override fun destroy(handle: Long) {
            destroyCalls++
            openHandles.remove(handle)
        }

        override fun primePairHistory44k(
            handle: Long,
            pairIndex: Int,
            stereoIn: FloatArray,
            inputOffsetFrames: Int,
            frameCount: Int,
        ) {
            val slots = requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            primeSlotDelay(slots[pairIndex], stereoIn, inputOffsetFrames * 2, frameCount)
        }

        override fun primePairHistory44kDirect(
            handle: Long,
            pairIndex: Int,
            stereoIn: ByteBuffer,
            inputOffsetFrames: Int,
            frameCount: Int,
        ) {
            require(stereoIn.isDirect) { "stereoIn must be direct ByteBuffer" }
            primeDirectCalls++
            val slots = requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            val arr = FloatArray(frameCount * 2)
            val fb = stereoIn.order(ByteOrder.nativeOrder()).asFloatBuffer()
            fb.position(inputOffsetFrames * 2)
            fb.get(arr, 0, arr.size)
            primeSlotDelay(slots[pairIndex], arr, 0, frameCount)
        }

        override fun processPairBlock44k(
            handle: Long,
            pairIndex: Int,
            stereoIn: FloatArray,
            vocalOut: FloatArray,
            accompOut: FloatArray?,
        ): Boolean {
            val slots = requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            processSlotDelayHalfVocal(slots[pairIndex], stereoIn, vocalOut, accompOut)
            return false
        }

        override fun processPairBlock44kDirect(
            handle: Long,
            pairIndex: Int,
            stereoIn: ByteBuffer,
            vocalOut: ByteBuffer,
            accompOut: ByteBuffer?,
        ): Boolean {
            require(stereoIn.isDirect && vocalOut.isDirect) { "buffers must be direct" }
            processDirectCalls++
            if (accompOut == null) processDirectNullAccompCalls++
            val slots = requireNotNull(openHandles[handle]) { "Invalid handle $handle" }
            val n = BsLocoRgModelContract.BLOCK_SAMPLES * 2
            val inArr = FloatArray(n)
            val vArr = FloatArray(n)
            val aArr = if (accompOut != null) FloatArray(n) else null
            stereoIn.order(ByteOrder.nativeOrder()).asFloatBuffer().get(inArr, 0, n)
            processSlotDelayHalfVocal(slots[pairIndex], inArr, vArr, aArr)
            vocalOut.order(ByteOrder.nativeOrder()).asFloatBuffer().put(vArr, 0, n)
            if (accompOut != null && aArr != null) {
                require(accompOut.isDirect) { "accompOut must be direct" }
                accompOut.order(ByteOrder.nativeOrder()).asFloatBuffer().put(aArr, 0, n)
            }
            return false
        }

        override fun resamplerCreate(inSampleRateHz: Int, outSampleRateHz: Int, channelCount: Int): Long {
            resamplerCreateCalls++
            val h = nextResamplerHandle++
            openResamplers[h] = PolyphaseSincResampler(inSampleRateHz, outSampleRateHz, channelCount)
            return h
        }

        override fun resamplerReset(resamplerHandle: Long) {
            requireNotNull(openResamplers[resamplerHandle]).reset()
        }

        override fun resamplerGetHalfTaps(resamplerHandle: Long): Int =
            requireNotNull(openResamplers[resamplerHandle]).halfTaps

        override fun resamplerMaxOutputFrames(resamplerHandle: Long, inputFrames: Int): Int =
            requireNotNull(openResamplers[resamplerHandle]).maxOutputFrames(inputFrames)

        override fun resamplerMaxDrainOutputFrames(resamplerHandle: Long): Int =
            requireNotNull(openResamplers[resamplerHandle]).maxDrainOutputFrames()

        override fun resamplerProcess(
            resamplerHandle: Long,
            input: FloatArray,
            inputOffsetFrames: Int,
            inputFrames: Int,
            output: FloatArray,
            outputOffsetFrames: Int,
        ): Int = requireNotNull(openResamplers[resamplerHandle]).process(
            input,
            inputFrames,
            output,
            inputOffsetFrames,
            outputOffsetFrames,
        )

        override fun resamplerProcessDirect(
            resamplerHandle: Long,
            input: ByteBuffer,
            inputOffsetFrames: Int,
            inputFrames: Int,
            output: ByteBuffer,
            outputOffsetFrames: Int,
        ): Int {
            require(input.isDirect && output.isDirect)
            resamplerProcessDirectCalls++
            val r = requireNotNull(openResamplers[resamplerHandle])
            val ch = r.channelCount
            val inArr = FloatArray(inputFrames * ch)
            val inFb = input.order(ByteOrder.nativeOrder()).asFloatBuffer()
            inFb.position(inputOffsetFrames * ch)
            inFb.get(inArr, 0, inArr.size)
            val outArr = FloatArray(r.maxOutputFrames(inputFrames) * ch)
            val produced = r.process(inArr, inputFrames, outArr)
            if (produced > 0) {
                val outFb = output.order(ByteOrder.nativeOrder()).asFloatBuffer()
                outFb.position(outputOffsetFrames * ch)
                outFb.put(outArr, 0, produced * ch)
            }
            return produced
        }

        override fun resamplerDrain(
            resamplerHandle: Long,
            output: FloatArray,
            outputOffsetFrames: Int,
        ): Int = requireNotNull(openResamplers[resamplerHandle]).drain(output, outputOffsetFrames)

        override fun resamplerDrainDirect(
            resamplerHandle: Long,
            output: ByteBuffer,
            outputOffsetFrames: Int,
        ): Int {
            require(output.isDirect)
            resamplerDrainDirectCalls++
            val r = requireNotNull(openResamplers[resamplerHandle])
            val ch = r.channelCount
            val outArr = FloatArray(r.maxDrainOutputFrames() * ch)
            val produced = r.drain(outArr)
            if (produced > 0) {
                val outFb = output.order(ByteOrder.nativeOrder()).asFloatBuffer()
                outFb.position(outputOffsetFrames * ch)
                outFb.put(outArr, 0, produced * ch)
            }
            return produced
        }

        override fun resamplerDestroy(resamplerHandle: Long) {
            resamplerDestroyCalls++
            openResamplers.remove(resamplerHandle)
        }

        private fun primeSlotDelay(slot: SlotState, src: FloatArray, srcOffsetFloats: Int, frameCount: Int) {
            val delayFloats = slot.delayBuf.size
            val countFloats = frameCount * 2
            if (countFloats >= delayFloats) {
                System.arraycopy(src, srcOffsetFloats + countFloats - delayFloats, slot.delayBuf, 0, delayFloats)
            } else {
                val keep = delayFloats - countFloats
                System.arraycopy(slot.delayBuf, countFloats, slot.delayBuf, 0, keep)
                System.arraycopy(src, srcOffsetFloats, slot.delayBuf, keep, countFloats)
            }
        }

        private fun processSlotDelayHalfVocal(
            slot: SlotState,
            inBlock: FloatArray,
            vocalOut: FloatArray,
            accompOut: FloatArray?,
        ) {
            val delayFloats = slot.delayBuf.size
            val blockFloats = inBlock.size
            val delayed = FloatArray(blockFloats)
            System.arraycopy(slot.delayBuf, 0, delayed, 0, delayFloats)
            System.arraycopy(inBlock, 0, delayed, delayFloats, blockFloats - delayFloats)
            System.arraycopy(inBlock, blockFloats - delayFloats, slot.delayBuf, 0, delayFloats)
            for (i in 0 until blockFloats) {
                val v = delayed[i] * 0.5f
                vocalOut[i] = v
                if (accompOut != null) {
                    accompOut[i] = delayed[i] - v
                }
            }
        }
    }

    @Test
    fun `recommended cpu threads reserves one core and caps at four`() {
        assertEquals(1, NativeCpuRuntimeProvider.recommendedCpuThreads(0))
        assertEquals(1, NativeCpuRuntimeProvider.recommendedCpuThreads(1))
        assertEquals(1, NativeCpuRuntimeProvider.recommendedCpuThreads(2))
        assertEquals(2, NativeCpuRuntimeProvider.recommendedCpuThreads(3))
        assertEquals(3, NativeCpuRuntimeProvider.recommendedCpuThreads(4))
        assertEquals(4, NativeCpuRuntimeProvider.recommendedCpuThreads(5))
        assertEquals(4, NativeCpuRuntimeProvider.recommendedCpuThreads(8))
        assertEquals(4, NativeCpuRuntimeProvider.recommendedCpuThreads(16))
    }

    @Test
    fun `runtime provider applies default and explicit thread counts`() = runBlocking {
        val modelFile = writeValidModel(cacheShape = intArrayOf(1, 189_184))
        val bridge = FakeNativeBridge()
        val provider = NativeCpuRuntimeProvider(
            nativeBridge = bridge,
            availableProcessorsProvider = { 4 },
        )

        val defaultSession = provider.createSession(modelFile, numThreads = null).getOrThrow()
        assertEquals(3, defaultSession.actualCpuThreads)
        assertEquals(3, bridge.lastNumThreads)
        assertEquals(modelFile.absolutePath, bridge.lastModelPath)
        assertEquals(Thread.currentThread(), bridge.lastCreateThread)
        defaultSession.close()

        val explicitSession = provider.createSession(modelFile, numThreads = 2).getOrThrow()
        assertEquals(2, explicitSession.actualCpuThreads)
        assertEquals(2, bridge.lastNumThreads)
        explicitSession.close()
    }

    @Test
    fun `runtime provider creates session from in-memory bytes and model sources`() = runBlocking {
        val modelBytes = writeValidModel(cacheShape = intArrayOf(1, 189_184)).readBytes()
        val bridge = FakeNativeBridge()
        val provider = NativeCpuRuntimeProvider(
            nativeBridge = bridge,
            availableProcessorsProvider = { 6 },
        )

        val bufSession = provider.createSession(
            modelSource = SeparationModelSource.fromBytes { modelBytes },
            numThreads = null,
        ).getOrThrow()
        assertEquals(4, bufSession.actualCpuThreads)
        assertEquals(1, bridge.createFromBufferCalls)
        assertEquals(0, bridge.createCalls)
        assertEquals(modelBytes.size, bridge.lastModelBytesSize)
        bufSession.close()

        val corruptRes = provider.createSession(ByteArray(32) { 0x7f }, numThreads = 2)
        assertTrue(corruptRes.isFailure)
        val corruptErr = corruptRes.exceptionOrNull() as? SessionCreationException
        assertEquals(SessionCreationFailureReason.INVALID_TFLITE_FORMAT, corruptErr?.reason)
        assertEquals(1, bridge.createFromBufferCalls)

        val missingRes = provider.createSession(
            modelSource = SeparationModelSource.fromFile(File(testDir, "does-not-exist.tflite")),
        )
        assertTrue(missingRes.isFailure)
        val missingErr = missingRes.exceptionOrNull() as? SessionCreationException
        assertEquals(SessionCreationFailureReason.MODEL_FILE_MISSING, missingErr?.reason)
        assertEquals(0, bridge.createCalls)
    }

    @Test
    fun `preflight rejects missing corrupt legacy v2 and official models before calling native create`() {
        val bridge = FakeNativeBridge()

        val missingError = assertThrowsSessionCreation {
            NativeCpuInferenceSession.create(File(testDir, "missing.tflite"), 2, bridge)
        }
        assertEquals(SessionCreationFailureReason.MODEL_FILE_MISSING, missingError.reason)

        val corruptFile = File(testDir, "corrupt.tflite").apply { writeBytes(ByteArray(32) { 0x7f }) }
        val corruptError = assertThrowsSessionCreation {
            NativeCpuInferenceSession.create(corruptFile, 2, bridge)
        }
        assertEquals(SessionCreationFailureReason.INVALID_TFLITE_FORMAT, corruptError.reason)

        // Legacy v2 model ([1, 8, 128, 4]) rejected before JNI create.
        val legacyV2File = writeModel(
            inputShapes = listOf(
                BsLocoRgModelContract.INPUT_PACKED_SHAPE,
                intArrayOf(1, 8, 128, 4),
                intArrayOf(1, 221_184),
            ),
            outputShapes = listOf(
                BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
                intArrayOf(1, 221_184),
            ),
            includeCustomOps = true,
        )
        val v2Error = assertThrowsSessionCreation {
            NativeCpuInferenceSession.create(legacyV2File, 2, bridge)
        }
        assertEquals(SessionCreationFailureReason.MODEL_CONTRACT_MISMATCH, v2Error.reason)

        // Official preset BS-LocoRG model (valid shapes, missing custom ops) rejected before JNI create.
        val officialPresetFile = writeModel(
            inputShapes = listOf(
                BsLocoRgModelContract.INPUT_PACKED_SHAPE,
                BsLocoRgModelContract.INPUT_ENV_SHAPE,
                BsLocoRgModelContract.INPUT_CACHE_SHAPE,
            ),
            outputShapes = listOf(
                BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
                BsLocoRgModelContract.OUTPUT_CACHE_SHAPE,
            ),
            includeCustomOps = false,
        )
        val officialError = assertThrowsSessionCreation {
            NativeCpuInferenceSession.create(officialPresetFile, 2, bridge)
        }
        assertEquals(SessionCreationFailureReason.MODEL_CONTRACT_MISMATCH, officialError.reason)

        // Legacy L=0 causal-bs-locorg-v1 custom-preset model rejected before JNI create.
        val legacyLa0File = writeModel(
            inputShapes = listOf(
                BsLocoRgModelContract.INPUT_PACKED_SHAPE,
                BsLocoRgModelContract.INPUT_ENV_SHAPE,
                intArrayOf(1, 147_840),
            ),
            outputShapes = listOf(
                BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
                intArrayOf(1, 147_840),
            ),
            includeCustomOps = true,
            description = "MLIR Converted.",
        )
        val la0Error = assertThrowsSessionCreation {
            NativeCpuInferenceSession.create(legacyLa0File, 2, bridge)
        }
        assertEquals(SessionCreationFailureReason.MODEL_CONTRACT_MISMATCH, la0Error.reason)
        assertEquals("Native create must not be invoked after preflight failure", 0, bridge.createCalls)
    }

    @Test
    fun `native load and init errors map to expected failure reasons`() {
        val modelFile = writeValidModel()

        val linkError = assertThrowsSessionCreation {
            NativeCpuInferenceSession.create(
                modelFile = modelFile,
                numThreads = 2,
                nativeBridge = FakeNativeBridge(createError = UnsatisfiedLinkError("missing .so")),
            )
        }
        assertEquals(SessionCreationFailureReason.RUNTIME_UNAVAILABLE, linkError.reason)

        val initError = assertThrowsSessionCreation {
            NativeCpuInferenceSession.create(
                modelFile = modelFile,
                numThreads = 2,
                nativeBridge = FakeNativeBridge(createError = IllegalStateException("xnnpack failed")),
            )
        }
        assertEquals(SessionCreationFailureReason.SESSION_INIT_FAILED, initError.reason)

        val nullHandleError = assertThrowsSessionCreation {
            NativeCpuInferenceSession.create(
                modelFile = modelFile,
                numThreads = 2,
                nativeBridge = FakeNativeBridge(returnNullHandle = true),
            )
        }
        assertEquals(SessionCreationFailureReason.SESSION_INIT_FAILED, nullHandleError.reason)
    }

    @Test
    fun `elastic pair scaling preserves slot isolation idempotent reconfigure and safe close`() {
        val modelFile = writeValidModel()
        val bridge = FakeNativeBridge(executionNodes = 25, fp16Active = true)
        val session = NativeCpuInferenceSession.create(modelFile, numThreads = 4, nativeBridge = bridge)

        assertEquals(1, session.activePairCount)
        assertEquals(25, session.executionPlanNodes())
        assertTrue(session.isFp16InferenceActive())
        assertEquals(1_280, session.envFloatCount())
        assertEquals(189_184, session.cacheFloatCount())

        session.configurePairCount(6)
        assertEquals(6, session.activePairCount)
        assertEquals(listOf(6), bridge.configureHistory)

        val packed = FloatArray(NativeCpuInferenceSession.PACKED_FLOAT_COUNT)
        val env = FloatArray(NativeCpuInferenceSession.ENV_FLOAT_COUNT)
        val vocal = FloatArray(NativeCpuInferenceSession.VOCAL_FLOAT_COUNT)
        val expected = FloatArray(6)

        for (step in 1..2) {
            for (p in 0 until 6) {
                val delta = (p + 1) * 10f
                packed[0] = delta
                session.runPair(p, packed, env, vocal)
                expected[p] += delta
                assertEquals("Slot $p state bleed on step $step", expected[p], vocal[0], 1e-5f)
            }
        }

        // Same-count configurePairCount(6) must be a no-op and must not wipe active caches.
        session.configurePairCount(6)
        assertEquals(listOf(6), bridge.configureHistory)
        packed[0] = 5f
        session.runPair(0, packed, env, vocal)
        expected[0] += 5f
        assertEquals(expected[0], vocal[0], 1e-5f)

        // resetPairCache(2) clears only slot 2.
        session.resetPairCache(2)
        expected[2] = 0f
        for (p in 0 until 6) {
            packed[0] = 1f
            session.runPair(p, packed, env, vocal)
            expected[p] += 1f
            assertEquals(expected[p], vocal[0], 1e-5f)
        }

        // resetCaches() clears all slots.
        session.resetCaches()
        packed[0] = 7f
        session.runPair(0, packed, env, vocal)
        assertEquals(7f, vocal[0], 1e-5f)

        // Expand up to 24 and shrink back to 1.
        session.configurePairCount(24)
        assertEquals(24, session.activePairCount)
        session.configurePairCount(1)
        assertEquals(1, session.activePairCount)
        assertEquals(listOf(6, 24, 1), bridge.configureHistory)

        // ensurePairCapacity grows non-destructively while keeping warm slot caches intact.
        packed[0] = 42f
        session.runPair(0, packed, env, vocal)
        assertEquals(42f, vocal[0], 1e-5f)
        session.ensurePairCapacity(1)
        assertTrue("No-op ensurePairCapacity(1) must skip JNI call", bridge.ensureCapacityHistory.isEmpty())
        session.ensurePairCapacity(3)
        assertEquals(3, session.activePairCount)
        assertEquals(listOf(3), bridge.ensureCapacityHistory)
        session.ensurePairCapacity(2)
        assertEquals(3, session.activePairCount)
        assertEquals(listOf(3), bridge.ensureCapacityHistory)
        packed[0] = 8f
        session.runPair(0, packed, env, vocal)
        assertEquals("Warm slot 0 cache must survive ensurePairCapacity", 50f, vocal[0], 1e-5f)
        packed[0] = 3f
        session.runPair(2, packed, env, vocal)
        assertEquals("Newly allocated slot 2 must start clean", 3f, vocal[0], 1e-5f)

        // Idempotent close destroys native handle once; post-close calls fail fast.
        session.close()
        session.close()
        assertEquals(1, bridge.destroyCalls)

        var threwAfterClose = false
        try {
            session.configurePairCount(1)
        } catch (_: IllegalStateException) {
            threwAfterClose = true
        }
        assertTrue(threwAfterClose)
    }

    @Test
    fun `engine delegates directly to native DirectByteBuffer block DSP and native resamplers including through SlicedInferenceSessionView`() {
        val bridge = FakeNativeBridge()
        val session = NativeCpuInferenceSession.create(writeValidModel(), numThreads = 2, nativeBridge = bridge)
        val pool = SharedInferenceSessionPool(session)
        val view = pool.leaseSlots(owner = "deck-1", pairCount = 1)!!
        val engine = CausalStreamingSeparationEngine(view, closeSessionOnClose = false)

        try {
            assertTrue("Engine must activate native block DSP through SlicedInferenceSessionView", engine.isUsingNativeBlockDsp)

            // 1. Direct 44.1 kHz stereo with primeHistory + full process + drainEos.
            assertTrue(
                engine.reconfigure(SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_FLOAT))
                    is AudioFormatValidationResult.Supported,
            )
            assertFalse(engine.isUsingNativeResamplers)

            val histFrames = 1_536
            val streamFrames = 6_000
            val hist = FloatArray(histFrames * 2) { i -> (0.2 * sin(2.0 * PI * 440.0 * (i / 2) / 44_100.0)).toFloat() }
            val stream = FloatArray(streamFrames * 2) { i -> (0.3 * sin(2.0 * PI * 660.0 * (i / 2) / 44_100.0)).toFloat() }

            engine.primeHistory(hist, histFrames)
            assertEquals(1, bridge.primeDirectCalls)

            val vocalOut = ArrayList<FloatArray>()
            val accompOut = ArrayList<FloatArray>()
            val consumer = StemOutputConsumer { v, a, n ->
                vocalOut.add(v.copyOf(n * 2))
                accompOut.add(a.copyOf(n * 2))
            }
            assertTrue(engine.process(stream, streamFrames, onOutput = consumer))
            assertTrue(engine.drainEos(onOutput = consumer))
            assertEquals(streamFrames.toLong(), engine.totalOutputFrames)
            assertTrue("Expected direct block DSP calls", bridge.processDirectCalls >= 2)
            assertEquals("Direct 44.1 kHz must request native accomp output", 0, bridge.processDirectNullAccompCalls)

            // Verify exact identity vocal + accomp == stream across all emitted frames.
            var cursor = 0
            for (chunkIdx in vocalOut.indices) {
                val v = vocalOut[chunkIdx]
                val a = accompOut[chunkIdx]
                for (i in v.indices) {
                    assertEquals(stream[cursor], v[i] + a[i], 1e-5f)
                    cursor++
                }
            }
            assertEquals(stream.size, cursor)

            // 2. Resampled 48 kHz stereo activates native resamplers and passes null accompOutDirect.
            assertTrue(
                engine.reconfigure(SeparationAudioFormat(48_000, 2, PcmEncoding.PCM_FLOAT))
                    is AudioFormatValidationResult.Supported,
            )
            assertTrue(engine.isUsingNativeResamplers)
            assertEquals(2, bridge.resamplerCreateCalls)

            val prevNullAccomp = bridge.processDirectNullAccompCalls
            val stream48 = FloatArray(8_000 * 2) { i -> (0.25 * sin(2.0 * PI * 1_000.0 * (i / 2) / 48_000.0)).toFloat() }
            var emitted48 = 0
            assertTrue(engine.process(stream48, 8_000) { v, a, n ->
                emitted48 += n
                for (i in 0 until n * 2) {
                    assertTrue(v[i].isFinite() && a[i].isFinite())
                }
            })
            assertTrue(engine.drainEos { _, _, n -> emitted48 += n })
            assertEquals(8_000, emitted48)
            assertTrue("Resampled path must pass null accompOutDirect", bridge.processDirectNullAccompCalls > prevNullAccomp)
            assertTrue("Expected native resamplerProcessDirect calls", bridge.resamplerProcessDirectCalls >= 2)
            assertTrue("Expected native resamplerDrainDirect calls", bridge.resamplerDrainDirectCalls >= 2)

            // Switching back to 44.1 kHz must cleanly destroy native resampler handles.
            assertTrue(
                engine.reconfigure(SeparationAudioFormat(44_100, 2, PcmEncoding.PCM_FLOAT))
                    is AudioFormatValidationResult.Supported,
            )
            assertEquals(2, bridge.resamplerDestroyCalls)
        } finally {
            engine.close()
            pool.close()
        }
        assertEquals(bridge.resamplerCreateCalls, bridge.resamplerDestroyCalls)
        assertEquals(1, bridge.destroyCalls)
    }

    @Test
    fun `invalid pair counts indices and tensor lengths fail fast`() {
        val session = NativeCpuInferenceSession.create(writeValidModel(), 2, FakeNativeBridge())
        try {
            for (badCount in intArrayOf(0, -1, 25)) {
                var threw = false
                try {
                    session.configurePairCount(badCount)
                } catch (_: IllegalArgumentException) {
                    threw = true
                }
                assertTrue("Expected pairCount=$badCount to fail", threw)

                var threwEnsure = false
                try {
                    session.ensurePairCapacity(badCount)
                } catch (_: IllegalArgumentException) {
                    threwEnsure = true
                }
                assertTrue("Expected ensurePairCapacity($badCount) to fail", threwEnsure)
            }

            val packed = FloatArray(NativeCpuInferenceSession.PACKED_FLOAT_COUNT)
            val env = FloatArray(NativeCpuInferenceSession.ENV_FLOAT_COUNT)
            val vocal = FloatArray(NativeCpuInferenceSession.VOCAL_FLOAT_COUNT)

            var threwPairIndex = false
            try {
                session.runPair(1, packed, env, vocal)
            } catch (_: IllegalArgumentException) {
                threwPairIndex = true
            }
            assertTrue(threwPairIndex)

            var threwPacked = false
            try {
                session.runPair(0, FloatArray(10), env, vocal)
            } catch (_: IllegalArgumentException) {
                threwPacked = true
            }
            assertTrue(threwPacked)

            var threwEnv = false
            try {
                session.runPair(0, packed, FloatArray(10), vocal)
            } catch (_: IllegalArgumentException) {
                threwEnv = true
            }
            assertTrue(threwEnv)

            var threwVocal = false
            try {
                session.runPair(0, packed, env, FloatArray(10))
            } catch (_: IllegalArgumentException) {
                threwVocal = true
            }
            assertTrue(threwVocal)
        } finally {
            session.close()
        }
    }

    private fun assertThrowsSessionCreation(block: () -> Unit): SessionCreationException {
        try {
            block()
        } catch (error: SessionCreationException) {
            return error
        }
        throw AssertionError("Expected SessionCreationException")
    }

    private fun writeValidModel(cacheShape: IntArray = BsLocoRgModelContract.INPUT_CACHE_SHAPE): File =
        writeModel(
            inputShapes = listOf(
                BsLocoRgModelContract.INPUT_PACKED_SHAPE,
                BsLocoRgModelContract.INPUT_ENV_SHAPE,
                cacheShape,
            ),
            outputShapes = listOf(
                BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
                cacheShape,
            ),
            includeCustomOps = true,
        )

    private fun writeModel(
        inputShapes: List<IntArray>,
        outputShapes: List<IntArray>,
        includeCustomOps: Boolean,
        description: String? = BsLocoRgModelContract.REQUIRED_MODEL_DESCRIPTION,
    ): File {
        val bytes = MinimalTfliteBuilder(inputShapes, outputShapes, includeCustomOps, description).build()
        return File(testDir, "model-${System.nanoTime()}.tflite").apply { writeBytes(bytes) }
    }

    private class MinimalTfliteBuilder(
        private val inputShapes: List<IntArray>,
        private val outputShapes: List<IntArray>,
        private val includeCustomOps: Boolean,
        private val description: String?,
    ) {
        private val bytes = ByteArray(8192)
        private var position = 8

        fun build(): ByteArray {
            bytes[4] = 'T'.code.toByte()
            bytes[5] = 'F'.code.toByte()
            bytes[6] = 'L'.code.toByte()
            bytes[7] = '3'.code.toByte()

            val hasDesc = description != null
            val model = table(intArrayOf(0, 4, 8, if (hasDesc) 12 else 0), objectSize = 16)
            val opCount = if (includeCustomOps) 3 else 1
            val opCodes = offsetVector(opCount)
            val subgraphs = offsetVector(1)
            putOffset(model + 4, opCodes.start)
            putOffset(model + 8, subgraphs.start)
            if (hasDesc) {
                putOffset(model + 12, writeString(description!!))
            }
            putInt(0, model)

            // Operator 0: ADD (builtin code 0)
            val addOp = table(intArrayOf(4, 0, 0, 12), objectSize = 16)
            putOffset(opCodes.data, addOp)
            bytes[addOp + 4] = 0
            putInt(addOp + 12, 0)

            if (includeCustomOps) {
                val customNames = listOf(
                    BsLocoRgModelContract.CUSTOM_OP_MINGRU_SCAN,
                    BsLocoRgModelContract.CUSTOM_OP_ROPE,
                )
                customNames.forEachIndexed { idx, name ->
                    val customOp = table(intArrayOf(4, 8, 0, 12), objectSize = 16)
                    putOffset(opCodes.data + (idx + 1) * 4, customOp)
                    bytes[customOp + 4] = BsLocoRgModelContract.BUILTIN_OP_CUSTOM.toByte()
                    putInt(customOp + 12, BsLocoRgModelContract.BUILTIN_OP_CUSTOM)
                    putOffset(customOp + 8, writeString(name))
                }
            }

            val subgraph = table(intArrayOf(4, 8, 12), objectSize = 16)
            putOffset(subgraphs.data, subgraph)

            val shapes = inputShapes + outputShapes
            val tensors = offsetVector(shapes.size)
            val inputs = intVector(inputShapes.indices.toList())
            val outputs = intVector(inputShapes.size until shapes.size)
            putOffset(subgraph + 4, tensors.start)
            putOffset(subgraph + 8, inputs.start)
            putOffset(subgraph + 12, outputs.start)

            shapes.forEachIndexed { index, shape ->
                val tensor = table(intArrayOf(4, 8), objectSize = 12)
                putOffset(tensors.data + index * 4, tensor)
                bytes[tensor + 8] = 0 // FLOAT32
                putOffset(tensor + 4, intVector(shape.toList()).start)
            }

            return bytes.copyOf(position)
        }

        private fun writeString(value: String): Int {
            val utf8 = value.toByteArray(Charsets.UTF_8)
            align(4)
            val start = position
            writeInt(utf8.size)
            for (b in utf8) writeByte(b.toInt())
            writeByte(0)
            return start
        }

        private fun table(fieldOffsets: IntArray, objectSize: Int): Int {
            align(2)
            val vtable = position
            writeShort(4 + fieldOffsets.size * 2)
            writeShort(objectSize)
            fieldOffsets.forEach(::writeShort)

            align(4)
            val table = position
            writeInt(table - vtable)
            repeat(objectSize - 4) { writeByte(0) }
            return table
        }

        private fun offsetVector(size: Int): Vector {
            align(4)
            val start = position
            writeInt(size)
            val data = position
            repeat(size) { writeInt(0) }
            return Vector(start, data)
        }

        private fun intVector(values: Iterable<Int>): Vector {
            val elements = values.toList()
            align(4)
            val start = position
            writeInt(elements.size)
            val data = position
            elements.forEach(::writeInt)
            return Vector(start, data)
        }

        private fun putOffset(field: Int, target: Int) = putInt(field, target - field)

        private fun putInt(offset: Int, value: Int) {
            bytes[offset] = value.toByte()
            bytes[offset + 1] = (value ushr 8).toByte()
            bytes[offset + 2] = (value ushr 16).toByte()
            bytes[offset + 3] = (value ushr 24).toByte()
        }

        private fun writeInt(value: Int) {
            putInt(position, value)
            position += 4
        }

        private fun writeShort(value: Int) {
            bytes[position] = value.toByte()
            bytes[position + 1] = (value ushr 8).toByte()
            position += 2
        }

        private fun writeByte(value: Int) {
            bytes[position++] = value.toByte()
        }

        private fun align(alignment: Int) {
            while (position % alignment != 0) writeByte(0)
        }

        private data class Vector(val start: Int, val data: Int)
    }
}
