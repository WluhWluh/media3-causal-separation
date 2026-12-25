package io.github.wluhwluh.separation.core.dsp

import android.net.Uri
import android.os.Build
import android.os.Process
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import io.github.wluhwluh.separation.core.model.BlockProcessMetrics
import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import io.github.wluhwluh.separation.core.model.HashMatchStatus
import io.github.wluhwluh.separation.core.model.LocalModelState
import io.github.wluhwluh.separation.core.model.PcmEncoding
import io.github.wluhwluh.separation.core.model.PinnedReleaseModelSpec
import io.github.wluhwluh.separation.core.model.SeparationAudioFormat
import io.github.wluhwluh.separation.core.repository.RealSourceSeparationModelRepository
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import io.github.wluhwluh.separation.core.runtime.NativeCpuInferenceSession
import io.github.wluhwluh.separation.core.runtime.NativeCpuRuntimeProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withContext
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.util.Locale
import java.util.concurrent.Executors
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * End-to-end on-device streaming separation integration test running a real pinned FP16 model through a
 * single [NativeCpuInferenceSession] and [CausalStreamingSeparationEngine] across consecutive
 * multi-format switches (`2ch 44.1k -> 6ch 48k -> 8ch Vorbis 48k -> 12ch 7.1.4 48k -> 1ch 44.1k -> 2ch 44.1k`).
 */
@RunWith(AndroidJUnit4::class)
class CausalSeparationEngineDeviceTest {

    private class StemCollector(private val channelCount: Int) : StemOutputConsumer {
        private val vocalChunks = ArrayList<FloatArray>()
        private val accompChunks = ArrayList<FloatArray>()
        var totalFrames: Int = 0
            private set

        override fun onStems(vocalInterleaved: FloatArray, accompInterleaved: FloatArray, frameCount: Int) {
            val n = frameCount * channelCount
            vocalChunks.add(vocalInterleaved.copyOf(n))
            accompChunks.add(accompInterleaved.copyOf(n))
            totalFrames += frameCount
        }

        fun vocalArray(): FloatArray = concat(vocalChunks)
        fun accompArray(): FloatArray = concat(accompChunks)

        private fun concat(chunks: List<FloatArray>): FloatArray {
            val out = FloatArray(totalFrames * channelCount)
            var pos = 0
            for (chunk in chunks) {
                System.arraycopy(chunk, 0, out, pos, chunk.size)
                pos += chunk.size
            }
            return out
        }
    }

    private data class PassResult(
        val vocal: FloatArray,
        val accomp: FloatArray,
        val metrics: List<BlockProcessMetrics>,
    )

    @Test
    fun singleSessionMultiFormatSwitchEndToEndOnRealFp16Model(): Unit = runBlocking {
        val targetContext = InstrumentationRegistry.getInstrumentation().targetContext
        val provider = NativeCpuRuntimeProvider()
        val repository = RealSourceSeparationModelRepository(
            context = targetContext,
            pinnedSpec = TEST_OFFICIAL_SPEC,
        )

        val abi = currentProcessAbi()
        val expectedThreads = NativeCpuRuntimeProvider.recommendedCpuThreads(
            Runtime.getRuntime().availableProcessors(),
        )
        val initialModelState = withContext(Dispatchers.Main) { repository.inspectLocalModel() }
        val modelFile = ensureOfficialFp16Model(repository, initialModelState)

        val workerDispatcher = Executors.newSingleThreadExecutor { runnable ->
            Thread(runnable, "Separation-DeviceTestWorker")
        }.asCoroutineDispatcher()

        try {
            withContext(workerDispatcher) {
                val session = provider.createSession(modelFile, numThreads = null).getOrThrow()
                val cpuSession = session as? NativeCpuInferenceSession
                assertNotNull("Expected NativeCpuInferenceSession implementation", cpuSession)
                cpuSession!!

                assertEquals(
                    "Unexpected CPU threads on $abi",
                    expectedThreads,
                    cpuSession.actualCpuThreads,
                )
                assertTrue(
                    "Expected valid BS-LocoRG execution plan nodes >= 1, got ${cpuSession.executionPlanNodes()}",
                    cpuSession.executionPlanNodes() >= 1,
                )
                assertEquals(NativeCpuInferenceSession.ENV_FLOAT_COUNT, cpuSession.envFloatCount())
                assertEquals(BsLocoRgModelContract.CACHE_FLOAT_COUNT, cpuSession.cacheFloatCount())
                Log.i(
                    TAG,
                    "Opened single NativeCpuInferenceSession: abi=$abi threads=${cpuSession.actualCpuThreads} nodes=${cpuSession.executionPlanNodes()} fp16=${cpuSession.isFp16InferenceActive()} model=${modelFile.name}",
                )

                val engine = CausalStreamingSeparationEngine(cpuSession)
                assertTrue("Expected engine to use native SIMD block DSP", engine.isUsingNativeBlockDsp)
                try {
                    // Pass 1: 2ch 44.1 kHz direct baseline (1P)
                    val pass1 = runFormatPass(
                        label = "2ch-44.1k",
                        engine = engine,
                        cpuSession = cpuSession,
                        format = SeparationAudioFormat(
                            sampleRateHz = 44_100,
                            channelCount = 2,
                            encoding = PcmEncoding.PCM_FLOAT,
                            channelMask = ChannelPairPlan.LAYOUT_STEREO,
                        ),
                        expectedPairCount = 1,
                        expectedBypassPhys = intArrayOf(),
                        totalFrames = 12_288,
                        chunkFrames = 1_024,
                        abi = abi,
                    )
                    val vocalRms = rms(pass1.vocal)
                    assertTrue("Expected real FP16 model to emit non-trivial vocal energy, rms=$vocalRms", vocalRms > 1e-4)

                    // Pass 2: 6ch (5.1 SMPTE) 48 kHz resampled residual (3P + LFE@3)
                    runFormatPass(
                        label = "6ch-5.1-48k",
                        engine = engine,
                        cpuSession = cpuSession,
                        format = SeparationAudioFormat(
                            sampleRateHz = 48_000,
                            channelCount = 6,
                            encoding = PcmEncoding.PCM_24BIT,
                            channelMask = ChannelPairPlan.LAYOUT_5POINT1,
                        ),
                        expectedPairCount = 3,
                        expectedBypassPhys = intArrayOf(3),
                        totalFrames = 14_400,
                        chunkFrames = 1_200,
                        abi = abi,
                    )

                    // Pass 3: 8ch (7.1 Vorbis/Opus physical layout) 48 kHz resampled residual (4P + LFE@7)
                    runFormatPass(
                        label = "8ch-7.1-vorbis-48k",
                        engine = engine,
                        cpuSession = cpuSession,
                        format = SeparationAudioFormat(
                            sampleRateHz = 48_000,
                            channelCount = 8,
                            encoding = PcmEncoding.PCM_FLOAT,
                            channelMask = SeparationAudioFormat.NO_CHANNEL_MASK,
                            outputChannelMapping = intArrayOf(0, 2, 1, 7, 5, 6, 3, 4),
                        ),
                        expectedPairCount = 4,
                        expectedBypassPhys = intArrayOf(7),
                        totalFrames = 14_400,
                        chunkFrames = 1_200,
                        abi = abi,
                    )

                    // Pass 4: 12ch (7.1.4 Atmos) 48 kHz resampled residual (6P + LFE@3)
                    runFormatPass(
                        label = "12ch-7.1.4-48k",
                        engine = engine,
                        cpuSession = cpuSession,
                        format = SeparationAudioFormat(
                            sampleRateHz = 48_000,
                            channelCount = 12,
                            encoding = PcmEncoding.PCM_FLOAT,
                            channelMask = ChannelPairPlan.LAYOUT_7POINT1POINT4,
                        ),
                        expectedPairCount = 6,
                        expectedBypassPhys = intArrayOf(3),
                        totalFrames = 9_600,
                        chunkFrames = 960,
                        abi = abi,
                    )

                    // Pass 5: 1ch (Mono) 44.1 kHz direct (elastic shrink 6P -> 1P)
                    runFormatPass(
                        label = "1ch-mono-44.1k",
                        engine = engine,
                        cpuSession = cpuSession,
                        format = SeparationAudioFormat(
                            sampleRateHz = 44_100,
                            channelCount = 1,
                            encoding = PcmEncoding.PCM_16BIT,
                            channelMask = ChannelPairPlan.LAYOUT_MONO,
                        ),
                        expectedPairCount = 1,
                        expectedBypassPhys = intArrayOf(),
                        totalFrames = 8_192,
                        chunkFrames = 777,
                        abi = abi,
                    )

                    // Pass 6: Return to 2ch 44.1 kHz + primeHistory(1536) + reset() bit-exact determinism
                    val stereoFormat = SeparationAudioFormat(
                        sampleRateHz = 44_100,
                        channelCount = 2,
                        encoding = PcmEncoding.PCM_FLOAT,
                        channelMask = ChannelPairPlan.LAYOUT_STEREO,
                    )
                    val validation = engine.reconfigure(stereoFormat)
                    assertTrue(validation is AudioFormatValidationResult.Supported)
                    assertEquals(1, cpuSession.activePairCount)

                    val histFrames = CausalStreamingSeparationEngine.WOLA_DELAY_SAMPLES
                    val streamFrames = 8_192
                    val fullInput = synthesizeRichTestSignal(histFrames + streamFrames, 2, 44_100)
                    val streamSlice = fullInput.copyOfRange(histFrames * 2, (histFrames + streamFrames) * 2)

                    val detRun1 = runPrimedStereo(engine, fullInput, histFrames, streamSlice, streamFrames)
                    engine.reset()
                    val detRun2 = runPrimedStereo(engine, fullInput, histFrames, streamSlice, streamFrames)

                    assertTrue("Real native CPU run must be deterministic after reset()", detRun1.vocal.contentEquals(detRun2.vocal))
                    assertTrue("Real native CPU accomp must be deterministic after reset()", detRun1.accomp.contentEquals(detRun2.accomp))
                    assertEquals(0, detRun1.metrics.count { it.nonFiniteRecovered })
                    assertEquals(0, detRun2.metrics.count { it.nonFiniteRecovered })
                    Log.i(
                        TAG,
                        "[$abi] 2ch-44.1k-primed-determinism PASS: frames=$streamFrames vocalRms=${"%.5f".format(Locale.US, rms(detRun1.vocal))}",
                    )
                } finally {
                    engine.close()
                }
            }
        } finally {
            workerDispatcher.close()
            provider.release()
        }
    }

    private suspend fun ensureOfficialFp16Model(
        repository: SourceSeparationModelRepository,
        initialState: LocalModelState,
    ): File {
        if (initialState is LocalModelState.Present &&
            initialState.hashMatchStatus == HashMatchStatus.MATCHES_PINNED &&
            initialState.file.isFile
        ) {
            return initialState.file
        }

        val targetContext = InstrumentationRegistry.getInstrumentation().targetContext
        val stagedFp16 = File(targetContext.cacheDir, TEST_OFFICIAL_SPEC.assetFileName)
        if (stagedFp16.isFile && stagedFp16.length() == TEST_OFFICIAL_SPEC.expectedByteSize) {
            val imported = repository.importLocalModel(Uri.fromFile(stagedFp16))
            assertTrue("Import staged FP16 failed: ${imported.exceptionOrNull()}", imported.isSuccess)
            val state = imported.getOrThrow()
            assertEquals(HashMatchStatus.MATCHES_PINNED, state.hashMatchStatus)
            return state.file
        }

        val downloaded = repository.downloadOfficialModel()
        assertTrue("Official FP16 download failed: ${downloaded.exceptionOrNull()}", downloaded.isSuccess)
        val state = downloaded.getOrThrow()
        assertEquals(HashMatchStatus.MATCHES_PINNED, state.hashMatchStatus)
        return state.file
    }

    private fun runFormatPass(
        label: String,
        engine: CausalStreamingSeparationEngine,
        cpuSession: NativeCpuInferenceSession,
        format: SeparationAudioFormat,
        expectedPairCount: Int,
        expectedBypassPhys: IntArray,
        totalFrames: Int,
        chunkFrames: Int,
        abi: String,
    ): PassResult {
        val validation = engine.reconfigure(format)
        assertTrue("$label: expected Supported, got $validation", validation is AudioFormatValidationResult.Supported)
        val plan = (validation as AudioFormatValidationResult.Supported).plan
        assertEquals("$label: pairCount mismatch", expectedPairCount, plan.pairCount)
        assertEquals("$label: NativeCpuInferenceSession activePairCount mismatch", expectedPairCount, cpuSession.activePairCount)
        assertEquals("$label: bypass physical slots mismatch", expectedBypassPhys.toList(), plan.bypassChannels.toList())

        val input = synthesizeRichTestSignal(totalFrames, format.channelCount, format.sampleRateHz)
        val collector = StemCollector(format.channelCount)
        val metrics = ArrayList<BlockProcessMetrics>()

        var offset = 0
        while (offset < totalFrames) {
            val take = minOf(chunkFrames, totalFrames - offset)
            val ok = engine.process(
                interleavedInput = input,
                frameCount = take,
                inputOffsetFrames = offset,
                onMetrics = { metrics.add(it) },
                onOutput = collector,
            )
            assertTrue("$label: process unexpectedly cancelled", ok)
            offset += take
        }
        assertTrue("$label: drainEos unexpectedly cancelled", engine.drainEos(onMetrics = { metrics.add(it) }, onOutput = collector))

        assertEquals("$label: totalOutputFrames != totalInputFrames", totalFrames.toLong(), engine.totalOutputFrames)
        assertEquals("$label: collector frames mismatch", totalFrames, collector.totalFrames)
        assertTrue("$label: expected >= 1 processed block", metrics.isNotEmpty())
        assertEquals("$label: nonFiniteRecovered must be 0", 0, metrics.count { it.nonFiniteRecovered })

        val vocal = collector.vocalArray()
        val accomp = collector.accompArray()
        val bypassSet = expectedBypassPhys.toSet()

        var maxIdentityErr = 0.0f
        var maxBypassVocal = 0.0f
        var maxBypassAccompErr = 0.0f
        var maxAbs = 0.0f
        val ch = format.channelCount
        for (f in 0 until totalFrames) {
            val base = f * ch
            for (c in 0 until ch) {
                val v = vocal[base + c]
                val a = accomp[base + c]
                val orig = input[base + c]
                assertTrue("$label: non-finite vocal at f=$f c=$c", v.isFinite())
                assertTrue("$label: non-finite accomp at f=$f c=$c", a.isFinite())
                maxAbs = maxOf(maxAbs, abs(v), abs(a))
                val err = abs((v + a) - orig)
                if (err > maxIdentityErr) maxIdentityErr = err
                if (c in bypassSet) {
                    if (abs(v) > maxBypassVocal) maxBypassVocal = abs(v)
                    val bErr = abs(a - orig)
                    if (bErr > maxBypassAccompErr) maxBypassAccompErr = bErr
                }
            }
        }
        assertTrue("$label: identity err=$maxIdentityErr", maxIdentityErr < 1e-5f)
        assertEquals("$label: LFE vocal must stay 0", 0.0f, maxBypassVocal, 0.0f)
        assertEquals("$label: LFE accomp must be bit-exact 0-offset aligned", 0.0f, maxBypassAccompErr, 0.0f)

        val sortedMs = metrics.map { it.elapsedMs }.sorted()
        val medianMs = sortedMs[sortedMs.size / 2]
        val maxMs = sortedMs.last()
        val medianRtf = medianMs / CausalStreamingSeparationEngine.BASE_BLOCK_BUDGET_MS
        Log.i(
            TAG,
            "[$abi] $label PASS: pairs=$expectedPairCount blocks=${metrics.size} median=${"%.2f".format(Locale.US, medianMs)}ms max=${"%.2f".format(Locale.US, maxMs)}ms rtf=${"%.3f".format(Locale.US, medianRtf)} maxAbs=${"%.3f".format(Locale.US, maxAbs)}",
        )
        return PassResult(vocal = vocal, accomp = accomp, metrics = metrics)
    }

    private fun runPrimedStereo(
        engine: CausalStreamingSeparationEngine,
        fullInput: FloatArray,
        histFrames: Int,
        streamSlice: FloatArray,
        streamFrames: Int,
    ): PassResult {
        engine.primeHistory(fullInput, histFrames)
        assertEquals(0L, engine.totalInputFrames)
        assertEquals(0L, engine.totalOutputFrames)

        val collector = StemCollector(2)
        val metrics = ArrayList<BlockProcessMetrics>()
        assertTrue(engine.process(streamSlice, streamFrames, onMetrics = { metrics.add(it) }, onOutput = collector))
        assertTrue(engine.drainEos(onMetrics = { metrics.add(it) }, onOutput = collector))
        assertEquals(streamFrames.toLong(), engine.totalOutputFrames)

        val vocal = collector.vocalArray()
        val accomp = collector.accompArray()
        var maxIdentityErr = 0.0f
        for (i in vocal.indices) {
            assertTrue("Non-finite primed vocal at $i", vocal[i].isFinite())
            assertTrue("Non-finite primed accomp at $i", accomp[i].isFinite())
            maxIdentityErr = maxOf(maxIdentityErr, abs((vocal[i] + accomp[i]) - streamSlice[i]))
        }
        assertTrue("Primed identity err=$maxIdentityErr", maxIdentityErr < 1e-5f)
        return PassResult(vocal = vocal, accomp = accomp, metrics = metrics)
    }

    private fun synthesizeRichTestSignal(
        totalFrames: Int,
        channelCount: Int,
        sampleRateHz: Int,
    ): FloatArray {
        val out = FloatArray(totalFrames * channelCount)
        val sr = sampleRateHz.toDouble()
        var phase = 0.0
        for (f in 0 until totalFrames) {
            val t = f / sr
            // Vibrato + pitch-glide harmonic vocal proxy (matching golden-v2) so Flagship LA4+SS+FO
            // cleanly activates vocal separation rather than rejecting a static organ-like sine chord.
            val f0 = 260.0 + 90.0 * sin(2.0 * PI * 1.7 * t) + 12.0 * sin(2.0 * PI * 5.8 * t)
            phase += 2.0 * PI * f0 / sr
            val env = 0.65 + 0.35 * sin(2.0 * PI * 2.4 * t + 0.3)
            val vocalCore = (
                0.22 * sin(phase) +
                    0.16 * sin(2.0 * phase + 0.4) +
                    0.11 * sin(3.0 * phase + 1.1) +
                    0.06 * sin(5.0 * phase + 2.0)
                ) * env
            val base = f * channelCount
            for (c in 0 until channelCount) {
                val chTone = 0.12 * sin(2.0 * PI * (82.4 + c * 75.0) * t)
                out[base + c] = (vocalCore * (0.92 + 0.04 * (c % 5)) + chTone).toFloat()
            }
        }
        return out
    }

    private fun rms(x: FloatArray): Double {
        var sum = 0.0
        for (v in x) sum += v.toDouble() * v.toDouble()
        return sqrt(sum / maxOf(1, x.size))
    }

    private fun currentProcessAbi(): String {
        val abis = if (Process.is64Bit()) Build.SUPPORTED_64_BIT_ABIS else Build.SUPPORTED_32_BIT_ABIS
        return abis.firstOrNull() ?: Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown"
    }

    companion object {
        private const val TAG = "CausalSepDeviceTest"

        private val TEST_OFFICIAL_SPEC = PinnedReleaseModelSpec(
            modelId = "bs-locorg-la4-200kT-custom-fp16",
            contractId = BsLocoRgModelContract.CONTRACT_ID,
            releaseTag = "causal-bs-locorg-v2",
            assetFileName = "bs-locorg-la4-200kT-custom-fp16.tflite",
            primaryUrl = "https://github.com/WluhWluh/bss-tflite/releases/download/causal-bs-locorg-v2/bs-locorg-la4-200kT-custom-fp16.tflite",
            expectedByteSize = 2_664_928L,
            expectedSha256 = "858a2e44b312e84ac54f9bb912dfff82cd124a7908a0950bb0277886c8d664d9",
        )
    }
}
