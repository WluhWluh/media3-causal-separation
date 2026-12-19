package io.github.wluhwluh.separation.media3.playback

import android.net.Uri
import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import io.github.wluhwluh.separation.core.model.HashMatchStatus
import io.github.wluhwluh.separation.core.model.LocalModelState
import io.github.wluhwluh.separation.core.model.ModelTransferState
import io.github.wluhwluh.separation.core.model.PcmEncoding
import io.github.wluhwluh.separation.core.model.PinnedReleaseModelSpec
import io.github.wluhwluh.separation.core.model.SeparationAudioFormat
import io.github.wluhwluh.separation.core.model.SessionCreationException
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import io.github.wluhwluh.separation.core.repository.SourceSeparationModelRepository
import io.github.wluhwluh.separation.core.runtime.SourceSeparationInferenceSession
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

class SeparationWorkerPoolTest {
    private companion object {
        val TEST_MODEL_SPEC = PinnedReleaseModelSpec(
            modelId = "bs-locorg-unified-200kT-custom-fp16",
            contractId = BsLocoRgModelContract.CONTRACT_ID,
            releaseTag = "v2.0.0",
            assetFileName = "unified-200kT-p3-custom-fp16.tflite",
            primaryUrl = "https://example.invalid/unified-200kT-p3-custom-fp16.tflite",
            expectedByteSize = 2_649_928L,
            expectedSha256 = "5e425ce25227182c5a51db4931dcaa87881146c2cb0bce77879b3881818f1a45",
        )
    }

    private class FakeGraceTimerScheduler : GraceTimerScheduler {
        data class ScheduledEntry(
            val delayMs: Long,
            val action: () -> Unit,
            var cancelled: Boolean = false,
        )

        val entries = CopyOnWriteArrayList<ScheduledEntry>()
        var shutdownCalled = false

        override fun schedule(delayMs: Long, action: () -> Unit): GraceTimerHandle {
            val entry = ScheduledEntry(delayMs, action)
            entries.add(entry)
            return GraceTimerHandle { entry.cancelled = true }
        }

        override fun shutdown() {
            shutdownCalled = true
        }

        fun fireLatestIfActive() {
            val latest = entries.lastOrNull() ?: return
            if (!latest.cancelled) {
                latest.action()
            }
        }
    }

    private class FakeInferenceSession(
        private val onRunPairHook: ((pairIndex: Int) -> Unit)? = null,
    ) : SourceSeparationInferenceSession {
        override val actualCpuThreads: Int = 4

        val configureCalls = AtomicInteger(0)
        val ensureCapacityHistory = CopyOnWriteArrayList<Int>()
        val runCalls = AtomicInteger(0)
        val runCallsPerSlot = IntArray(24)
        val closed = AtomicBoolean(false)
        val closeLatch = CountDownLatch(1)

        override fun configurePairCount(pairCount: Int) {
            configureCalls.incrementAndGet()
        }

        override fun ensurePairCapacity(minPairCount: Int) {
            ensureCapacityHistory.add(minPairCount)
        }

        override fun runPair(
            pairIndex: Int,
            packedInput: FloatArray,
            envInput: FloatArray,
            vocalOutput: FloatArray,
        ) {
            onRunPairHook?.invoke(pairIndex)
            runCallsPerSlot[pairIndex]++
            // Identity-copy input spectrum so WOLA synthesis produces non-zero aligned vocal output.
            System.arraycopy(packedInput, 0, vocalOutput, 0, minOf(packedInput.size, vocalOutput.size))
            runCalls.incrementAndGet()
        }

        override fun resetPairCache(pairIndex: Int) = Unit
        override fun resetCaches() = Unit

        override fun close() {
            closed.set(true)
            closeLatch.countDown()
        }
    }

    private class FakeModelRepository(
        @Volatile var localState: LocalModelState,
    ) : SourceSeparationModelRepository {
        override val pinnedSpec: PinnedReleaseModelSpec = TEST_MODEL_SPEC
        override val transferState: StateFlow<ModelTransferState> = MutableStateFlow(ModelTransferState.Idle)
        val inspectThreadName = AtomicReference<String?>(null)

        override suspend fun inspectLocalModel(): LocalModelState {
            inspectThreadName.set(Thread.currentThread().name)
            return localState
        }

        override suspend fun downloadOfficialModel(): Result<LocalModelState.Present> =
            Result.failure(UnsupportedOperationException())

        override suspend fun downloadModelFromUrl(url: String): Result<LocalModelState.Present> =
            Result.failure(UnsupportedOperationException())

        override suspend fun importLocalModel(uri: Uri): Result<LocalModelState.Present> =
            Result.failure(UnsupportedOperationException())

        override fun cancelTransfer() = Unit
        override suspend fun deleteLocalModel() = Unit
    }

    private class FakeRuntimeProvider(
        private val sessionBuilder: (File) -> Result<FakeInferenceSession>,
    ) : SourceSeparationRuntimeProvider {
        val createCalls = AtomicInteger(0)
        val createdSessions = CopyOnWriteArrayList<FakeInferenceSession>()
        val createThreadName = AtomicReference<String?>(null)

        override suspend fun createSession(
            modelFile: File,
            numThreads: Int?,
        ): Result<SourceSeparationInferenceSession> {
            createCalls.incrementAndGet()
            createThreadName.set(Thread.currentThread().name)
            return sessionBuilder(modelFile).onSuccess { createdSessions.add(it) }
        }

        override fun release() = Unit
    }

    private fun presentModelState(): LocalModelState.Present = LocalModelState.Present(
        file = File("fake-model.tflite"),
        byteSize = 2_649_928L,
        sha256 = TEST_MODEL_SPEC.expectedSha256,
        hashMatchStatus = HashMatchStatus.MATCHES_PINNED,
    )

    private val stereo44k = SeparationAudioFormat(
        sampleRateHz = BsLocoRgModelContract.SAMPLE_RATE_HZ,
        channelCount = 2,
        encoding = PcmEncoding.PCM_16BIT,
    )

    @Test
    fun coldStartRunsOffCallerThreadProcessesChunksAndConservesEosFrames() {
        val callerThread = Thread.currentThread().name
        val modelRepo = FakeModelRepository(presentModelState())
        val runtimeProvider = FakeRuntimeProvider { Result.success(FakeInferenceSession()) }
        val wetRing = WetStemRingBuffer()
        val readyLatch = CountDownLatch(1)
        val eosLatch = CountDownLatch(1)
        val eosCursor = AtomicLong(-1L)

        val pool = SeparationWorkerPool(
            runtimeProvider = runtimeProvider,
            modelRepository = modelRepo,
            graceTimerScheduler = FakeGraceTimerScheduler(),
            threadPrioritySetter = {},
        )
        val stream = pool.registerStream(
            wetStemRingBuffer = wetRing,
            overloadTracker = SeparationOverloadTracker(),
            listener = object : SeparationWorkerListener {
                override fun onSessionReady() = readyLatch.countDown()
                override fun onEosDrained(generation: Long, wetReadyCursor: Long) {
                    eosCursor.set(wetReadyCursor)
                    eosLatch.countDown()
                }
            },
        )

        try {
            assertTrue(stream.ensureSessionStarted())
            assertTrue("Session should become ready asynchronously", readyLatch.await(3, TimeUnit.SECONDS))
            assertTrue(stream.isSessionReady)
            assertTrue(
                "Expected worker thread prefix, got ${modelRepo.inspectThreadName.get()}",
                modelRepo.inspectThreadName.get()?.startsWith(SeparationWorkerPool.WORKER_THREAD_NAME) == true,
            )
            assertNotEquals(callerThread, runtimeProvider.createThreadName.get())

            val gen = stream.invalidateGeneration()
            wetRing.configure(channelCount = 2, capacityFrames = 16_384, generation = gen, startFrame = 0L)
            assertTrue(stream.submitPrepareStream(gen, stereo44k))

            val totalInputFrames = 5_000
            val chunk = stream.acquireInputBuffer(totalInputFrames * 2)
            for (i in 0 until totalInputFrames * 2) {
                chunk[i] = 0.25f
            }
            assertTrue(stream.submitProcessChunk(gen, chunk, totalInputFrames, playbackSpeed = 1.0f))
            assertTrue(stream.submitDrainEos(gen, playbackSpeed = 1.0f))

            assertTrue("EOS drain should finish cleanly", eosLatch.await(3, TimeUnit.SECONDS))
            assertEquals(totalInputFrames.toLong(), eosCursor.get())
            assertEquals(totalInputFrames, wetRing.availableFramesFrom(gen, 0L))

            val session = runtimeProvider.createdSessions.single()
            assertEquals("Single stereo stream should keep 1-slot capacity", listOf(1), session.ensureCapacityHistory)
            assertEquals(0, session.configureCalls.get())
        } finally {
            assertTrue(pool.shutdownBlocking(2_000L))
            assertTrue(runtimeProvider.createdSessions.single().closed.get())
        }
    }

    @Test
    fun coldStartFailuresReportTransientReasonsWithoutPersistingErrorState() {
        val modelRepo = FakeModelRepository(LocalModelState.Missing)
        val failNextCreate = AtomicBoolean(true)
        val runtimeProvider = FakeRuntimeProvider {
            if (failNextCreate.getAndSet(false)) {
                Result.failure(
                    SessionCreationException(
                        reason = SessionCreationFailureReason.MODEL_CONTRACT_MISMATCH,
                        message = "Input tensor shape mismatch",
                    ),
                )
            } else {
                Result.success(FakeInferenceSession())
            }
        }
        val failures = CopyOnWriteArrayList<SessionCreationFailureReason>()
        val firstFailLatch = CountDownLatch(1)
        val secondFailLatch = CountDownLatch(1)
        val readyLatch = CountDownLatch(1)

        val pool = SeparationWorkerPool(
            runtimeProvider = runtimeProvider,
            modelRepository = modelRepo,
            graceTimerScheduler = FakeGraceTimerScheduler(),
            threadPrioritySetter = {},
        )
        val stream = pool.registerStream(
            wetStemRingBuffer = WetStemRingBuffer(),
            overloadTracker = SeparationOverloadTracker(),
            listener = object : SeparationWorkerListener {
                override fun onSessionInitFailed(reason: SessionCreationFailureReason, detail: String?) {
                    failures.add(reason)
                    if (failures.size == 1) firstFailLatch.countDown()
                    if (failures.size == 2) secondFailLatch.countDown()
                }

                override fun onSessionReady() = readyLatch.countDown()
            },
        )

        try {
            // Attempt 1: model file missing.
            assertTrue(stream.ensureSessionStarted())
            assertTrue(firstFailLatch.await(3, TimeUnit.SECONDS))
            assertEquals(SessionCreationFailureReason.MODEL_FILE_MISSING, failures[0])
            assertFalse(stream.isSessionReady)

            // Attempt 2: model present, but FlatBuffer / contract validation fails.
            modelRepo.localState = presentModelState()
            assertTrue(stream.ensureSessionStarted())
            assertTrue(secondFailLatch.await(3, TimeUnit.SECONDS))
            assertEquals(SessionCreationFailureReason.MODEL_CONTRACT_MISMATCH, failures[1])

            // Attempt 3: valid model installed -> recovers immediately with zero persisted fault.
            assertTrue(stream.ensureSessionStarted())
            assertTrue(readyLatch.await(3, TimeUnit.SECONDS))
            assertTrue(stream.isSessionReady)
        } finally {
            assertTrue(pool.shutdownBlocking(2_000L))
        }
    }

    @Test
    fun releasingMidColdStartClosesOrphanSessionWithoutLeak() {
        val enteredCreate = CountDownLatch(1)
        val allowCreateReturn = CountDownLatch(1)
        val readyCount = AtomicInteger(0)

        val runtimeProvider = FakeRuntimeProvider {
            enteredCreate.countDown()
            allowCreateReturn.await(3, TimeUnit.SECONDS)
            Result.success(FakeInferenceSession())
        }
        val pool = SeparationWorkerPool(
            runtimeProvider = runtimeProvider,
            modelRepository = FakeModelRepository(presentModelState()),
            graceTimerScheduler = FakeGraceTimerScheduler(),
            threadPrioritySetter = {},
        )
        val stream = pool.registerStream(
            wetStemRingBuffer = WetStemRingBuffer(),
            overloadTracker = SeparationOverloadTracker(),
            listener = object : SeparationWorkerListener {
                override fun onSessionReady() {
                    readyCount.incrementAndGet()
                }
            },
        )

        try {
            assertTrue(stream.ensureSessionStarted())
            assertTrue(enteredCreate.await(3, TimeUnit.SECONDS))

            // Cancel while createSession() is still compiling on the worker thread.
            stream.releaseSessionNow()
            allowCreateReturn.countDown()

            val waitDeadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3)
            while (runtimeProvider.createdSessions.isEmpty() && System.nanoTime() < waitDeadline) {
                Thread.sleep(5)
            }
            val created = runtimeProvider.createdSessions.single()
            assertTrue("Orphan session must be closed immediately", created.closeLatch.await(3, TimeUnit.SECONDS))
            assertTrue(created.closed.get())
            assertEquals(0, readyCount.get())
            assertFalse(stream.isSessionReady)
        } finally {
            assertTrue(pool.shutdownBlocking(2_000L))
        }
    }

    @Test
    fun generationPreemptionAbortsMultiPairBlockAndRecoversCleanlyOnNextGeneration() {
        val enteredFirstSlot = CountDownLatch(1)
        val releaseFirstSlot = CountDownLatch(1)
        val firstRunBlocked = AtomicBoolean(true)
        val runtimeFaults = CopyOnWriteArrayList<String>()
        val readyLatch = CountDownLatch(1)
        val gen2EosLatch = CountDownLatch(1)
        val gen2Cursor = AtomicLong(-1L)

        val session = FakeInferenceSession { pairIndex ->
            if (pairIndex == 0 && firstRunBlocked.getAndSet(false)) {
                enteredFirstSlot.countDown()
                releaseFirstSlot.await(3, TimeUnit.SECONDS)
            }
        }
        val wetRing = WetStemRingBuffer()
        val pool = SeparationWorkerPool(
            runtimeProvider = FakeRuntimeProvider { Result.success(session) },
            modelRepository = FakeModelRepository(presentModelState()),
            graceTimerScheduler = FakeGraceTimerScheduler(),
            threadPrioritySetter = {},
        )
        val stream = pool.registerStream(
            wetStemRingBuffer = wetRing,
            overloadTracker = SeparationOverloadTracker(),
            listener = object : SeparationWorkerListener {
                override fun onSessionReady() = readyLatch.countDown()
                override fun onEosDrained(generation: Long, wetReadyCursor: Long) {
                    gen2Cursor.set(wetReadyCursor)
                    gen2EosLatch.countDown()
                }

                override fun onRuntimeFault(detail: String?) {
                    runtimeFaults.add(detail ?: "unknown")
                }
            },
        )

        try {
            assertTrue(stream.ensureSessionStarted())
            assertTrue(readyLatch.await(3, TimeUnit.SECONDS))

            // 5.1 (6ch -> 3 inference pairs) so cancellation happens mid-block between slot 0 and slot 1.
            val surround44k = SeparationAudioFormat(44_100, 6, PcmEncoding.PCM_16BIT)
            val gen1 = stream.invalidateGeneration()
            wetRing.configure(channelCount = 6, capacityFrames = 16_384, generation = gen1, startFrame = 0L)
            assertTrue(stream.submitPrepareStream(gen1, surround44k))
            val chunk1 = stream.acquireInputBuffer(4_096 * 6)
            assertTrue(stream.submitProcessChunk(gen1, chunk1, 4_096))

            assertTrue(enteredFirstSlot.await(3, TimeUnit.SECONDS))

            // Preempt mid-block (seek) and immediately start generation 2 on the same format.
            val gen2 = stream.invalidateGeneration()
            wetRing.resetForGeneration(newGeneration = gen2, startFrame = 0L)
            assertTrue(stream.submitPrepareStream(gen2, surround44k))
            val chunk2 = stream.acquireInputBuffer(4_096 * 6)
            assertTrue(stream.submitProcessChunk(gen2, chunk2, 4_096))
            assertTrue(stream.submitDrainEos(gen2))

            releaseFirstSlot.countDown()

            assertTrue("Generation 2 should recover and drain cleanly", gen2EosLatch.await(3, TimeUnit.SECONDS))
            assertTrue("No dirtyAfterCancel fault should occur: $runtimeFaults", runtimeFaults.isEmpty())
            assertEquals(4_096L, gen2Cursor.get())
        } finally {
            assertTrue(pool.shutdownBlocking(2_000L))
        }
    }

    @Test
    fun fiveConsecutiveOverBudgetBlocksAtSpeedUpTriggerOverloadCallback() {
        val fakeClockNs = AtomicLong(0L)
        // Each runPair advances the fake clock by 70 ms (> 61.92 ms budget at 1.5x speed).
        val slowSession = FakeInferenceSession {
            fakeClockNs.addAndGet(TimeUnit.MILLISECONDS.toNanos(70L))
        }
        val readyLatch = CountDownLatch(1)
        val overloadLatch = CountDownLatch(1)
        val reportedCount = AtomicInteger(0)

        val wetRing = WetStemRingBuffer()
        val pool = SeparationWorkerPool(
            runtimeProvider = FakeRuntimeProvider { Result.success(slowSession) },
            modelRepository = FakeModelRepository(presentModelState()),
            graceTimerScheduler = FakeGraceTimerScheduler(),
            nanoTimeProvider = fakeClockNs::get,
            threadPrioritySetter = {},
        )
        val stream = pool.registerStream(
            wetStemRingBuffer = wetRing,
            overloadTracker = SeparationOverloadTracker(warmupBlocks = 0),
            listener = object : SeparationWorkerListener {
                override fun onSessionReady() = readyLatch.countDown()
                override fun onOverloadDetected(
                    consecutiveCount: Int,
                    lastElapsedMs: Double,
                    effectiveBudgetMs: Double,
                ) {
                    reportedCount.set(consecutiveCount)
                    overloadLatch.countDown()
                }
            },
        )

        try {
            assertTrue(stream.ensureSessionStarted())
            assertTrue(readyLatch.await(3, TimeUnit.SECONDS))

            val gen = stream.invalidateGeneration()
            wetRing.configure(channelCount = 2, capacityFrames = 32_768, generation = gen, startFrame = 0L)
            assertTrue(stream.submitPrepareStream(gen, stereo44k))

            repeat(5) {
                val buf = stream.acquireInputBuffer(4_096 * 2)
                assertTrue(stream.submitProcessChunk(gen, buf, 4_096, playbackSpeed = 1.5f))
            }

            assertTrue("Overload callback must fire on the 5th slow block", overloadLatch.await(3, TimeUnit.SECONDS))
            assertEquals(5, reportedCount.get())
        } finally {
            assertTrue(pool.shutdownBlocking(2_000L))
        }
    }

    @Test
    fun graceTimerCancelsOnReopenReleasesOnExpiryAndRestartsCleanly() {
        val timer = FakeGraceTimerScheduler()
        val runtimeProvider = FakeRuntimeProvider { Result.success(FakeInferenceSession()) }
        val readyCount = AtomicInteger(0)
        var readyLatch = CountDownLatch(1)
        val expiredCount = AtomicInteger(0)

        val pool = SeparationWorkerPool(
            runtimeProvider = runtimeProvider,
            modelRepository = FakeModelRepository(presentModelState()),
            graceTimerScheduler = timer,
            threadPrioritySetter = {},
        )
        val stream = pool.registerStream(
            wetStemRingBuffer = WetStemRingBuffer(),
            overloadTracker = SeparationOverloadTracker(),
            listener = object : SeparationWorkerListener {
                override fun onSessionReady() {
                    readyCount.incrementAndGet()
                    readyLatch.countDown()
                }
            },
        )

        try {
            assertTrue(stream.ensureSessionStarted())
            assertTrue(readyLatch.await(3, TimeUnit.SECONDS))
            val session1 = runtimeProvider.createdSessions[0]

            // Manual disable starts 15 s grace window; re-enabling cancels it and keeps hot session.
            stream.scheduleGraceRelease(onExpired = { expiredCount.incrementAndGet() })
            assertEquals(SeparationWorkerPool.DEFAULT_GRACE_RELEASE_DELAY_MS, timer.entries.last().delayMs)
            stream.cancelGraceRelease()
            timer.fireLatestIfActive()

            assertEquals(0, expiredCount.get())
            assertFalse(session1.closed.get())
            assertTrue(stream.isSessionReady)
            assertEquals(1, runtimeProvider.createCalls.get())

            // Next grace window expires -> invokes callback, closes session1, and stops idle worker.
            stream.scheduleGraceRelease(onExpired = { expiredCount.incrementAndGet() })
            timer.fireLatestIfActive()

            assertEquals(1, expiredCount.get())
            assertTrue("Session 1 must close when grace expires", session1.closeLatch.await(3, TimeUnit.SECONDS))
            assertTrue(session1.closed.get())
            assertFalse(stream.isSessionReady)

            // Re-enabling after expiry lazily spawns a fresh worker and session.
            readyLatch = CountDownLatch(1)
            assertTrue(stream.ensureSessionStarted())
            assertTrue(readyLatch.await(3, TimeUnit.SECONDS))
            assertEquals(2, runtimeProvider.createCalls.get())
            assertEquals(2, readyCount.get())
            val session2 = runtimeProvider.createdSessions[1]
            assertFalse(session2.closed.get())

            // shutdownBlocking synchronously closes session2, stops worker, and rejects future starts.
            assertTrue(pool.shutdownBlocking(2_000L))
            assertTrue(session2.closed.get())
            assertFalse(pool.isWorkerAlive)
            assertTrue(timer.shutdownCalled)
            assertFalse(stream.ensureSessionStarted())
        } finally {
            pool.shutdownBlocking(1_000L)
        }
    }

    @Test
    fun pausedBackpressuredStandbyStreamNeverBlocksActivePrimaryStreamAndGrowsSlotsOnDemand() {
        val session = FakeInferenceSession()
        val runtime = FakeRuntimeProvider { Result.success(session) }
        val pool = SeparationWorkerPool(
            runtimeProvider = runtime,
            modelRepository = FakeModelRepository(presentModelState()),
            graceTimerScheduler = FakeGraceTimerScheduler(),
            threadPrioritySetter = {},
        )
        try {
            val ringA = WetStemRingBuffer()
            val ringB = WetStemRingBuffer()
            // Give ringB a tiny unread capacity (4,096 frames) so a single block fills it completely.
            ringA.configure(channelCount = 2, capacityFrames = 32_768, generation = 1L, startFrame = 0L, retainedTailFrames = 4_096)
            ringB.configure(channelCount = 2, capacityFrames = 4_096, generation = 1L, startFrame = 0L, retainedTailFrames = 0)

            val readyA = CountDownLatch(1)
            val readyB = CountDownLatch(1)
            val producedA = AtomicInteger(0)
            val producedB = AtomicInteger(0)
            val doneA = CountDownLatch(4)

            val streamA = pool.registerStream(
                wetStemRingBuffer = ringA,
                overloadTracker = SeparationOverloadTracker(),
                listener = object : SeparationWorkerListener {
                    override fun onSessionReady() = readyA.countDown()
                    override fun onStemsProduced(generation: Long, wetReadyCursor: Long) {
                        producedA.incrementAndGet()
                        doneA.countDown()
                    }
                },
            )
            val streamB = pool.registerStream(
                wetStemRingBuffer = ringB,
                overloadTracker = SeparationOverloadTracker(),
                listener = object : SeparationWorkerListener {
                    override fun onSessionReady() = readyB.countDown()
                    override fun onStemsProduced(generation: Long, wetReadyCursor: Long) {
                        producedB.incrementAndGet()
                    }
                },
            )

            assertTrue(streamA.ensureSessionStarted())
            assertTrue(streamB.ensureSessionStarted())
            assertTrue("Session must become ready", readyA.await(3, TimeUnit.SECONDS))
            assertEquals("Only ONE native session should be created for both streams", 1, runtime.createCalls.get())
            assertEquals("Shared pool must never call destructive configurePairCount", 0, session.configureCalls.get())

            val genA = streamA.invalidateGeneration()
            val genB = streamB.invalidateGeneration()
            ringA.resetForGeneration(genA, 0L)
            ringB.resetForGeneration(genB, 0L)

            assertTrue(streamA.submitPrepareStream(genA, stereo44k))
            assertTrue(streamB.submitPrepareStream(genB, stereo44k))

            // Flood paused stream B (never drained) with 4 blocks; its ring fills after block 1.
            repeat(4) {
                val buf = streamB.acquireInputBuffer(4_096 * 2)
                assertTrue(streamB.submitProcessChunk(genB, buf, 4_096, 1.0f))
            }
            // Feed 6 blocks into active stream A (enough to emit >= 4 wet chunks).
            repeat(6) {
                val buf = streamA.acquireInputBuffer(4_096 * 2)
                assertTrue(streamA.submitProcessChunk(genA, buf, 4_096, 1.0f))
            }

            assertTrue(
                "Active stream A must keep producing stems without head-of-line stalling on full stream B",
                doneA.await(3, TimeUnit.SECONDS),
            )
            assertTrue(producedA.get() >= 4)
            assertEquals("Slots grow lazily 1 -> 2 via ensurePairCapacity", listOf(1, 2), session.ensureCapacityHistory)
            assertEquals("Shared pool must never call destructive configurePairCount", 0, session.configureCalls.get())

            // Unregistering stream B must NOT tear down the shared session or interrupt stream A.
            assertTrue(streamB.shutdownBlocking())
            assertTrue(streamA.isSessionReady)
            assertEquals(1, runtime.createCalls.get())
        } finally {
            pool.shutdownBlocking()
        }
    }
}
