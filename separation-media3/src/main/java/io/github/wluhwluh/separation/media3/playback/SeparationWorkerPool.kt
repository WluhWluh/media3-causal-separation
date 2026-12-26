package io.github.wluhwluh.separation.media3.playback

import android.os.Process
import io.github.wluhwluh.separation.core.dsp.AudioFormatGate
import io.github.wluhwluh.separation.core.dsp.AudioFormatValidationResult
import io.github.wluhwluh.separation.core.dsp.CausalStreamingSeparationEngine
import io.github.wluhwluh.separation.core.diagnostics.SeparationDiagnostics
import io.github.wluhwluh.separation.core.model.BlockProcessMetrics
import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import io.github.wluhwluh.separation.core.model.EngineFormatFailureReason
import io.github.wluhwluh.separation.core.model.ResolvedModelPayload
import io.github.wluhwluh.separation.core.model.SeparationAudioFormat
import io.github.wluhwluh.separation.core.model.SeparationModelSource
import io.github.wluhwluh.separation.core.model.SessionCreationException
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import io.github.wluhwluh.separation.core.runtime.SharedInferenceSessionPool
import io.github.wluhwluh.separation.core.runtime.SourceSeparationRuntimeProvider
import kotlinx.coroutines.runBlocking
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.ScheduledExecutorService
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.locks.ReentrantLock
import kotlin.concurrent.withLock
import kotlin.math.ceil

/**
 * Cancellable handle returned by [GraceTimerScheduler.schedule].
 */
internal fun interface GraceTimerHandle {
    fun cancel()
}

/**
 * Minimal delayed-task scheduler driving the unity-gain grace release window.
 */
internal interface GraceTimerScheduler {
    fun schedule(delayMs: Long, action: () -> Unit): GraceTimerHandle
    fun shutdown() {}
}

/**
 * Default [GraceTimerScheduler] backed by a single daemon thread.
 */
internal class DefaultGraceTimerScheduler : GraceTimerScheduler {
    private val executor: ScheduledExecutorService = Executors.newSingleThreadScheduledExecutor { runnable ->
        Thread(runnable, GRACE_TIMER_THREAD_NAME).apply { isDaemon = true }
    }

    override fun schedule(delayMs: Long, action: () -> Unit): GraceTimerHandle {
        val future = executor.schedule(action, delayMs.coerceAtLeast(0L), TimeUnit.MILLISECONDS)
        return GraceTimerHandle { future.cancel(false) }
    }

    override fun shutdown() {
        executor.shutdownNow()
    }

    private companion object {
        const val GRACE_TIMER_THREAD_NAME = "Media3-SepGraceTimer"
    }
}

/**
 * Lifecycle and processing observer invoked from the separation worker thread.
 */
internal interface SeparationWorkerListener {
    fun onSessionReady() {}
    fun onSessionInitFailed(reason: SessionCreationFailureReason, detail: String?) {}
    fun onFormatRejected(generation: Long, reason: EngineFormatFailureReason) {}
    fun onStemsProduced(generation: Long, wetReadyCursor: Long) {}
    fun onEosDrained(generation: Long, wetReadyCursor: Long) {}
    fun onPerformanceLoadUpdated(loadPercent: Int?) {}
    fun onOverloadDetected(consecutiveCount: Int, lastElapsedMs: Double, effectiveBudgetMs: Double) {}
    fun onRuntimeFault(detail: String?) {}
}

/**
 * Unified single-worker, dynamically growing multi-slot inference scheduler servicing one or more
 * concurrent [SourceSeparationAudioSink] bindings over a single native XNNPACK session.
 *
 * Design invariants:
 * - **1× native session & thread pool**: all registered streams (single-player N=1 or multi-deck
 *   N>1) share one lazy-started `Media3-SepWorker` thread, one model weight allocation, and one
 *   [SharedInferenceSessionPool] starting at 1 slot (`~0.9 MiB`) and growing on demand without
 *   clearing warm slot caches.
 * - **Strict cache isolation**: each stream leases disjoint recurrent-cache slots via
 *   `SharedInferenceSessionPool.leaseSlots(...)`; resetting or releasing one stream never disturbs
 *   another active stream's causal caches.
 * - **Zero head-of-line blocking**: streams whose `WetStemRingBuffer` is full (e.g. a paused
 *   standby deck pre-buffered ahead of crossfade) automatically yield worker turns to runnable
 *   streams instead of sleeping inside the shared worker loop.
 * - **Fair round-robin interleaving**: active overlapping streams execute one chunk/block per turn
 *   in round-robin order so neither outgoing nor incoming deck starves during transitions.
 */
internal class SeparationWorkerPool(
    private val runtimeProvider: SourceSeparationRuntimeProvider,
    private val modelSource: SeparationModelSource,
    private val graceTimerScheduler: GraceTimerScheduler = DefaultGraceTimerScheduler(),
    private val ownsGraceTimerScheduler: Boolean = true,
    private val numCpuThreads: Int? = null,
    private val nanoTimeProvider: () -> Long = System::nanoTime,
    private val threadPrioritySetter: () -> Unit = {
        runCatching { Process.setThreadPriority(WORKER_THREAD_PRIORITY) }
    },
) {
    enum class SessionState {
        IDLE,
        LOADING,
        READY,
    }

    private sealed interface PoolCommand {
        data class StartSession(val epoch: Long) : PoolCommand
        data class ReleaseStream(val stream: StreamHandle) : PoolCommand
        data class UnregisterStream(val stream: StreamHandle, val doneLatch: CountDownLatch) : PoolCommand
        data class ReleaseSharedSession(val epoch: Long) : PoolCommand
        data object Shutdown : PoolCommand
    }

    internal sealed interface StreamCommand {
        val generation: Long

        data class PrepareStream(
            override val generation: Long,
            val format: SeparationAudioFormat,
            val historyInterleaved: FloatArray?,
            val historyFrameCount: Int,
            val enqueuedNs: Long = 0L,
        ) : StreamCommand

        data class ProcessChunk(
            override val generation: Long,
            val interleavedInput: FloatArray,
            val frameCount: Int,
            val playbackSpeed: Float,
            val enqueuedNs: Long = 0L,
        ) : StreamCommand

        data class DrainEos(
            override val generation: Long,
            val playbackSpeed: Float,
        ) : StreamCommand
    }

    internal inner class StreamHandle(
        val streamId: Long,
        internal val wetStemRingBuffer: WetStemRingBuffer,
        internal val overloadTracker: SeparationOverloadTracker,
        internal val listener: SeparationWorkerListener,
    ) {
        internal val generationCounter = AtomicLong(0L)
        internal val backpressured = AtomicBoolean(false)

        // Guarded by pool [lock].
        internal val commandQueue = ArrayDeque<StreamCommand>()
        internal var wantsSession: Boolean = false
        internal var closed: Boolean = false
        internal var activeGraceTimer: GraceTimerHandle? = null
        internal var graceToken: Long = 0L

        // Active engine reference written on worker thread, cancelled lock-free from any thread.
        @Volatile
        internal var activeEngine: CausalStreamingSeparationEngine? = null

        // Confined strictly to the worker thread.
        internal var configuredFormat: SeparationAudioFormat? = null
        internal var preparedGeneration: Long = UNPREPARED_GENERATION
        internal var preparedEngineGeneration: Long = 0L

        // Worker-thread confined diagnostic counter; reset on every PrepareStream.
        internal var diagProcessChunksLogged: Int = 0

        val isSessionReady: Boolean
            get() = !closed && wantsSession && sharedSessionState == SessionState.READY

        val isSessionLoading: Boolean
            get() = !closed && wantsSession && sharedSessionState == SessionState.LOADING

        fun currentGeneration(): Long = generationCounter.get()

        fun acquireInputBuffer(requiredFloats: Int): FloatArray =
            this@SeparationWorkerPool.acquireInputBuffer(requiredFloats)

        fun recycleInputBuffer(buffer: FloatArray?) =
            this@SeparationWorkerPool.recycleInputBuffer(buffer)

        fun ensureSessionStarted(): Boolean =
            this@SeparationWorkerPool.ensureSessionStarted(this)

        fun invalidateGeneration(): Long =
            this@SeparationWorkerPool.invalidateStreamGeneration(this)

        fun submitPrepareStream(
            generation: Long,
            format: SeparationAudioFormat,
            historyInterleaved: FloatArray? = null,
            historyFrameCount: Int = 0,
        ): Boolean = this@SeparationWorkerPool.submitPrepareStream(
            stream = this,
            generation = generation,
            format = format,
            historyInterleaved = historyInterleaved,
            historyFrameCount = historyFrameCount,
        )

        fun submitProcessChunk(
            generation: Long,
            interleavedInput: FloatArray,
            frameCount: Int,
            playbackSpeed: Float = 1.0f,
        ): Boolean = this@SeparationWorkerPool.submitProcessChunk(
            stream = this,
            generation = generation,
            interleavedInput = interleavedInput,
            frameCount = frameCount,
            playbackSpeed = playbackSpeed,
        )

        fun submitDrainEos(
            generation: Long,
            playbackSpeed: Float = 1.0f,
        ): Boolean = this@SeparationWorkerPool.submitDrainEos(
            stream = this,
            generation = generation,
            playbackSpeed = playbackSpeed,
        )

        fun scheduleGraceRelease(
            delayMs: Long = DEFAULT_GRACE_RELEASE_DELAY_MS,
            onExpired: () -> Unit,
        ) = this@SeparationWorkerPool.scheduleGraceRelease(this, delayMs, onExpired)

        fun cancelGraceRelease() =
            this@SeparationWorkerPool.cancelGraceRelease(this)

        fun releaseSessionNow() =
            this@SeparationWorkerPool.releaseStreamSessionNow(this)

        /** Releases per-stream engine & leased slots on `AudioSink.reset()` without stopping the shared session. */
        fun releaseStreamSlots() =
            this@SeparationWorkerPool.releaseStreamSlots(this)

        /** Hints to the worker loop that wet output space was freed on this stream's ring buffer. */
        fun notifyOutputConsumed() {
            if (backpressured.compareAndSet(true, false)) {
                this@SeparationWorkerPool.signalWorker()
            }
        }

        fun shutdownBlocking(timeoutMs: Long = DEFAULT_SHUTDOWN_TIMEOUT_MS): Boolean =
            this@SeparationWorkerPool.unregisterStreamBlocking(this, timeoutMs)
    }

    private val lock = ReentrantLock()
    private val hasWork = lock.newCondition()
    private val poolCommandQueue = ArrayDeque<PoolCommand>()
    private val streams = ArrayList<StreamHandle>()
    private val bufferPool = ArrayDeque<FloatArray>(MAX_POOLED_BUFFERS)

    private var streamSequence: Long = 0L
    private var roundRobinIndex: Int = 0
    private var workerThread: Thread? = null
    private var sessionEpoch: Long = 0L
    private var shutdownRequested: Boolean = false

    @Volatile
    var sharedSessionState: SessionState = SessionState.IDLE
        private set

    // Confined strictly to the worker thread.
    private var activeSessionPool: SharedInferenceSessionPool? = null

    val isWorkerAlive: Boolean
        get() = lock.withLock { workerThread?.isAlive == true }

    /** Registers a new stream client on this worker pool. */
    fun registerStream(
        wetStemRingBuffer: WetStemRingBuffer,
        overloadTracker: SeparationOverloadTracker,
        listener: SeparationWorkerListener = object : SeparationWorkerListener {},
    ): StreamHandle = lock.withLock {
        check(!shutdownRequested) { "SeparationWorkerPool is already shut down" }
        val handle = StreamHandle(
            streamId = ++streamSequence,
            wetStemRingBuffer = wetStemRingBuffer,
            overloadTracker = overloadTracker,
            listener = listener,
        )
        streams.add(handle)
        handle
    }

    fun acquireInputBuffer(requiredFloats: Int): FloatArray {
        require(requiredFloats >= 0) { "requiredFloats must be >= 0, got $requiredFloats" }
        if (requiredFloats == 0) return EMPTY_FLOATS
        lock.withLock {
            val iter = bufferPool.iterator()
            while (iter.hasNext()) {
                val candidate = iter.next()
                if (candidate.size >= requiredFloats) {
                    iter.remove()
                    return candidate
                }
            }
        }
        return FloatArray(requiredFloats)
    }

    fun recycleInputBuffer(buffer: FloatArray?) {
        if (buffer == null || buffer.isEmpty()) return
        lock.withLock {
            recycleInputBufferLocked(buffer)
        }
    }

    /**
     * Permanently shuts down the worker pool, cancels all grace timers, closes all stream engines
     * and the shared native session, and waits up to [timeoutMs] for the worker thread to exit.
     */
    fun shutdownBlocking(timeoutMs: Long = DEFAULT_SHUTDOWN_TIMEOUT_MS): Boolean {
        val threadToJoin: Thread? = lock.withLock {
            shutdownRequested = true
            sessionEpoch++
            sharedSessionState = SessionState.IDLE
            for (stream in streams) {
                stream.closed = true
                stream.wantsSession = false
                cancelGraceReleaseLocked(stream)
                invalidateStreamGenerationLocked(stream)
            }
            poolCommandQueue.clear()
            val thread = workerThread
            if (thread != null) {
                poolCommandQueue.addLast(PoolCommand.Shutdown)
                hasWork.signalAll()
            }
            thread
        }

        if (ownsGraceTimerScheduler) {
            runCatching { graceTimerScheduler.shutdown() }
        }

        if (threadToJoin == null || threadToJoin === Thread.currentThread()) {
            return true
        }
        return try {
            threadToJoin.join(timeoutMs.coerceAtLeast(1L))
            !threadToJoin.isAlive
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            !threadToJoin.isAlive
        }
    }

    private fun ensureSessionStarted(stream: StreamHandle): Boolean = lock.withLock {
        if (shutdownRequested || stream.closed) return false
        cancelGraceReleaseLocked(stream)
        stream.wantsSession = true
        if (sharedSessionState == SessionState.READY || sharedSessionState == SessionState.LOADING) {
            if (workerThread != null) {
                hasWork.signalAll()
                return true
            }
        }
        val epoch = ++sessionEpoch
        sharedSessionState = SessionState.LOADING
        poolCommandQueue.addLast(PoolCommand.StartSession(epoch))
        startWorkerLocked()
        hasWork.signalAll()
        true
    }

    private fun invalidateStreamGeneration(stream: StreamHandle): Long = lock.withLock {
        invalidateStreamGenerationLocked(stream)
    }

    private fun submitPrepareStream(
        stream: StreamHandle,
        generation: Long,
        format: SeparationAudioFormat,
        historyInterleaved: FloatArray?,
        historyFrameCount: Int,
    ): Boolean {
        val accepted = lock.withLock {
            if (shutdownRequested || stream.closed || !stream.wantsSession ||
                generation != stream.generationCounter.get()
            ) {
                false
            } else {
                stream.commandQueue.addLast(
                    StreamCommand.PrepareStream(
                        generation = generation,
                        format = format,
                        historyInterleaved = historyInterleaved,
                        historyFrameCount = historyFrameCount,
                        enqueuedNs = if (SeparationDiagnostics.enabled) System.nanoTime() else 0L,
                    ),
                )
                hasWork.signalAll()
                true
            }
        }
        if (!accepted) {
            recycleInputBuffer(historyInterleaved)
        }
        return accepted
    }

    private fun submitProcessChunk(
        stream: StreamHandle,
        generation: Long,
        interleavedInput: FloatArray,
        frameCount: Int,
        playbackSpeed: Float,
    ): Boolean {
        val accepted = lock.withLock {
            if (shutdownRequested || stream.closed || !stream.wantsSession ||
                generation != stream.generationCounter.get()
            ) {
                false
            } else {
                stream.commandQueue.addLast(
                    StreamCommand.ProcessChunk(
                        generation = generation,
                        interleavedInput = interleavedInput,
                        frameCount = frameCount,
                        playbackSpeed = playbackSpeed,
                        enqueuedNs = if (SeparationDiagnostics.enabled) System.nanoTime() else 0L,
                    ),
                )
                hasWork.signalAll()
                true
            }
        }
        if (!accepted) {
            recycleInputBuffer(interleavedInput)
        }
        return accepted
    }

    private fun submitDrainEos(
        stream: StreamHandle,
        generation: Long,
        playbackSpeed: Float,
    ): Boolean = lock.withLock {
        if (shutdownRequested || stream.closed || !stream.wantsSession ||
            generation != stream.generationCounter.get()
        ) {
            return false
        }
        stream.commandQueue.addLast(
            StreamCommand.DrainEos(
                generation = generation,
                playbackSpeed = playbackSpeed,
            ),
        )
        hasWork.signalAll()
        true
    }

    private fun scheduleGraceRelease(
        stream: StreamHandle,
        delayMs: Long,
        onExpired: () -> Unit,
    ) {
        lock.withLock {
            if (shutdownRequested || stream.closed) return
            cancelGraceReleaseLocked(stream)
            val token = ++stream.graceToken
            stream.activeGraceTimer = graceTimerScheduler.schedule(delayMs) {
                handleGraceTimerExpired(stream, token, onExpired)
            }
        }
    }

    private fun cancelGraceRelease(stream: StreamHandle) {
        lock.withLock {
            cancelGraceReleaseLocked(stream)
        }
    }

    private fun handleGraceTimerExpired(
        stream: StreamHandle,
        token: Long,
        onExpired: () -> Unit,
    ) {
        val shouldExpire = lock.withLock {
            if (shutdownRequested || stream.closed || token != stream.graceToken) {
                false
            } else {
                stream.activeGraceTimer = null
                true
            }
        }
        if (!shouldExpire) return
        onExpired()
        releaseStreamSessionNow(stream)
    }

    private fun releaseStreamSessionNow(stream: StreamHandle) {
        lock.withLock {
            cancelGraceReleaseLocked(stream)
            val hadDemand = stream.wantsSession
            stream.wantsSession = false
            stream.backpressured.set(false)
            invalidateStreamGenerationLocked(stream)

            val anyRemainingDemand = anyLiveStreamWantsSessionLocked()
            if (workerThread != null) {
                if (hadDemand || stream.activeEngine != null) {
                    poolCommandQueue.addLast(PoolCommand.ReleaseStream(stream))
                }
                if (!anyRemainingDemand && sharedSessionState != SessionState.IDLE) {
                    val epoch = ++sessionEpoch
                    sharedSessionState = SessionState.IDLE
                    poolCommandQueue.addLast(PoolCommand.ReleaseSharedSession(epoch))
                }
                hasWork.signalAll()
            } else if (!anyRemainingDemand) {
                sessionEpoch++
                sharedSessionState = SessionState.IDLE
            }
        }
    }

    private fun releaseStreamSlots(stream: StreamHandle) {
        lock.withLock {
            if (shutdownRequested || stream.closed) return
            stream.backpressured.set(false)
            invalidateStreamGenerationLocked(stream)
            if (workerThread != null && stream.activeEngine != null) {
                poolCommandQueue.addLast(PoolCommand.ReleaseStream(stream))
                hasWork.signalAll()
            }
        }
    }

    private fun unregisterStreamBlocking(stream: StreamHandle, timeoutMs: Long): Boolean {
        var latchToAwait: CountDownLatch? = null
        val onWorkerThread = lock.withLock {
            if (stream.closed) {
                return true
            }
            stream.closed = true
            stream.wantsSession = false
            stream.backpressured.set(false)
            cancelGraceReleaseLocked(stream)
            invalidateStreamGenerationLocked(stream)
            streams.remove(stream)
            if (streams.isNotEmpty()) {
                roundRobinIndex %= streams.size
            } else {
                roundRobinIndex = 0
            }

            val anyRemainingDemand = anyLiveStreamWantsSessionLocked()
            val worker = workerThread
            if (worker != null && worker !== Thread.currentThread()) {
                val latch = CountDownLatch(1)
                latchToAwait = latch
                poolCommandQueue.addLast(PoolCommand.UnregisterStream(stream, latch))
                if (!anyRemainingDemand && sharedSessionState != SessionState.IDLE) {
                    val epoch = ++sessionEpoch
                    sharedSessionState = SessionState.IDLE
                    poolCommandQueue.addLast(PoolCommand.ReleaseSharedSession(epoch))
                }
                hasWork.signalAll()
                false
            } else {
                if (!anyRemainingDemand) {
                    sessionEpoch++
                    sharedSessionState = SessionState.IDLE
                }
                worker === Thread.currentThread()
            }
        }

        if (onWorkerThread) {
            closeStreamEngine(stream)
            return true
        }
        val latch = latchToAwait ?: return true
        return try {
            latch.await(timeoutMs.coerceAtLeast(1L), TimeUnit.MILLISECONDS)
        } catch (_: InterruptedException) {
            Thread.currentThread().interrupt()
            false
        }
    }

    private fun signalWorker() {
        lock.withLock {
            hasWork.signalAll()
        }
    }

    private fun cancelGraceReleaseLocked(stream: StreamHandle) {
        stream.graceToken++
        stream.activeGraceTimer?.cancel()
        stream.activeGraceTimer = null
    }

    private fun invalidateStreamGenerationLocked(stream: StreamHandle): Long {
        val nextGen = stream.generationCounter.incrementAndGet()
        stream.activeEngine?.cancelPending()
        purgeStaleStreamCommandsLocked(stream, nextGen)
        return nextGen
    }

    private fun purgeStaleStreamCommandsLocked(stream: StreamHandle, validGeneration: Long) {
        if (stream.commandQueue.isEmpty()) return
        val iter = stream.commandQueue.iterator()
        while (iter.hasNext()) {
            val cmd = iter.next()
            if (cmd.generation != validGeneration) {
                iter.remove()
                when (cmd) {
                    is StreamCommand.PrepareStream -> recycleInputBufferLocked(cmd.historyInterleaved)
                    is StreamCommand.ProcessChunk -> recycleInputBufferLocked(cmd.interleavedInput)
                    is StreamCommand.DrainEos -> Unit
                }
            }
        }
    }

    private fun recycleInputBufferLocked(buffer: FloatArray?) {
        if (buffer == null || buffer.isEmpty()) return
        if (bufferPool.size < MAX_POOLED_BUFFERS) {
            bufferPool.addLast(buffer)
        }
    }

    private fun anyLiveStreamWantsSessionLocked(): Boolean {
        for (i in streams.indices) {
            val s = streams[i]
            if (!s.closed && s.wantsSession) return true
        }
        return false
    }

    private fun startWorkerLocked() {
        if (workerThread != null) return
        val thread = Thread(::workerLoop, WORKER_THREAD_NAME).apply {
            isDaemon = true
        }
        workerThread = thread
        thread.start()
    }

    private fun workerLoop() {
        threadPrioritySetter()
        try {
            while (true) {
                var poolCmd: PoolCommand? = null
                var nextStream: StreamHandle? = null
                var streamCmd: StreamCommand? = null
                var shouldIdleCleanup = false

                lock.withLock {
                    while (true) {
                        if (poolCommandQueue.isNotEmpty()) {
                            poolCmd = poolCommandQueue.removeFirst()
                            break
                        }

                        val picked = pickNextRunnableStreamCommandLocked()
                        if (picked != null) {
                            nextStream = picked.first
                            streamCmd = picked.second
                            break
                        }

                        val hasBackpressured = hasAnyBackpressuredStreamLocked()
                        val anyDemand = anyLiveStreamWantsSessionLocked()
                        if (!hasBackpressured && (shutdownRequested || !anyDemand)) {
                            // Perform native cleanup BEFORE clearing workerThread so a racing
                            // ensureSessionStarted() cannot spawn a second overlapping worker thread.
                            shouldIdleCleanup = true
                            break
                        }

                        try {
                            if (hasBackpressured) {
                                hasWork.awaitNanos(BACKPRESSURE_POLL_NANOS)
                            } else {
                                hasWork.await()
                            }
                        } catch (_: InterruptedException) {
                            if (shutdownRequested) {
                                shouldIdleCleanup = true
                                break
                            }
                        }
                    }
                }

                if (shouldIdleCleanup) {
                    closeAllStreamsAndSharedSession()
                    val canExit = lock.withLock {
                        if (shutdownRequested) {
                            purgeAllRemainingCommandsLocked()
                            workerThread = null
                            true
                        } else if (poolCommandQueue.isEmpty() &&
                            !anyLiveStreamWantsSessionLocked() &&
                            !hasAnyBackpressuredStreamLocked()
                        ) {
                            workerThread = null
                            true
                        } else {
                            false
                        }
                    }
                    if (canExit) return
                    continue
                }

                val currentPoolCmd = poolCmd
                if (currentPoolCmd != null) {
                    when (currentPoolCmd) {
                        is PoolCommand.StartSession -> handleStartSession(currentPoolCmd.epoch)
                        is PoolCommand.ReleaseStream -> closeStreamEngine(currentPoolCmd.stream)
                        is PoolCommand.UnregisterStream -> {
                            closeStreamEngine(currentPoolCmd.stream)
                            currentPoolCmd.doneLatch.countDown()
                        }

                        is PoolCommand.ReleaseSharedSession -> {
                            val stillIdle = lock.withLock {
                                sessionEpoch == currentPoolCmd.epoch && !anyLiveStreamWantsSessionLocked()
                            }
                            if (stillIdle) {
                                closeAllStreamsAndSharedSession()
                            }
                        }

                        PoolCommand.Shutdown -> {
                            closeAllStreamsAndSharedSession()
                            lock.withLock {
                                purgeAllRemainingCommandsLocked()
                                workerThread = null
                            }
                            return
                        }
                    }
                    continue
                }

                val targetStream = nextStream ?: continue
                val targetCmd = streamCmd ?: continue
                when (targetCmd) {
                    is StreamCommand.PrepareStream -> handlePrepareStream(targetStream, targetCmd)
                    is StreamCommand.ProcessChunk -> handleProcessChunk(targetStream, targetCmd)
                    is StreamCommand.DrainEos -> handleDrainEos(targetStream, targetCmd)
                }
            }
        } finally {
            val stillOwner = lock.withLock { workerThread === Thread.currentThread() }
            if (stillOwner) {
                closeAllStreamsAndSharedSession()
            }
            lock.withLock {
                // Release any waiting UnregisterStream latches if worker exited abnormally.
                while (poolCommandQueue.isNotEmpty()) {
                    val remaining = poolCommandQueue.removeFirst()
                    if (remaining is PoolCommand.UnregisterStream) {
                        remaining.doneLatch.countDown()
                    }
                }
                if (workerThread === Thread.currentThread()) {
                    workerThread = null
                }
            }
        }
    }

    private fun pickNextRunnableStreamCommandLocked(): Pair<StreamHandle, StreamCommand>? {
        val count = streams.size
        if (count == 0) return null
        val start = roundRobinIndex % count
        for (offset in 0 until count) {
            val idx = (start + offset) % count
            val stream = streams[idx]
            if (stream.closed || !stream.wantsSession || stream.commandQueue.isEmpty()) {
                stream.backpressured.set(false)
                continue
            }

            // Discard stale commands at the head of this stream's queue before inspecting readiness.
            while (stream.commandQueue.isNotEmpty()) {
                val head = stream.commandQueue.first()
                if (head.generation != stream.generationCounter.get()) {
                    stream.commandQueue.removeFirst()
                    when (head) {
                        is StreamCommand.PrepareStream -> recycleInputBufferLocked(head.historyInterleaved)
                        is StreamCommand.ProcessChunk -> recycleInputBufferLocked(head.interleavedInput)
                        is StreamCommand.DrainEos -> Unit
                    }
                } else {
                    break
                }
            }
            if (stream.commandQueue.isEmpty()) {
                stream.backpressured.set(false)
                continue
            }

            val head = stream.commandQueue.first()
            if (isCommandRunnableNow(stream, head)) {
                stream.backpressured.set(false)
                val cmd = stream.commandQueue.removeFirst()
                roundRobinIndex = (idx + 1) % count
                return stream to cmd
            } else {
                stream.backpressured.set(true)
            }
        }
        return null
    }

    private fun isCommandRunnableNow(stream: StreamHandle, cmd: StreamCommand): Boolean {
        return when (cmd) {
            is StreamCommand.PrepareStream -> true
            is StreamCommand.ProcessChunk -> {
                val required = minRequiredFreeFramesForChunk(stream, cmd.frameCount)
                stream.wetStemRingBuffer.freeFrames(cmd.generation) >= required
            }

            is StreamCommand.DrainEos -> {
                val required = minRequiredFreeFramesForEos(stream)
                stream.wetStemRingBuffer.freeFrames(cmd.generation) >= required
            }
        }
    }

    private fun hasAnyBackpressuredStreamLocked(): Boolean {
        for (i in streams.indices) {
            val s = streams[i]
            if (!s.closed && s.wantsSession && s.commandQueue.isNotEmpty()) {
                return true
            }
        }
        return false
    }

    private fun minRequiredFreeFramesForChunk(stream: StreamHandle, chunkFrames: Int): Int {
        val sr = stream.configuredFormat?.sampleRateHz ?: BsLocoRgModelContract.SAMPLE_RATE_HZ
        val blockAtSourceRate = ceil(
            (BsLocoRgModelContract.BLOCK_SAMPLES.toDouble() * sr.toDouble()) /
                BsLocoRgModelContract.SAMPLE_RATE_HZ.toDouble(),
        ).toInt()
        val expected = maxOf(chunkFrames, blockAtSourceRate) + RESAMPLER_EMIT_MARGIN_FRAMES
        val halfUnreadCap = (stream.wetStemRingBuffer.unreadCapacityFrames() / 2).coerceAtLeast(1)
        return minOf(expected, halfUnreadCap)
    }

    private fun minRequiredFreeFramesForEos(stream: StreamHandle): Int {
        val sr = stream.configuredFormat?.sampleRateHz ?: BsLocoRgModelContract.SAMPLE_RATE_HZ
        val twoBlocksAtSourceRate = ceil(
            (2.0 * BsLocoRgModelContract.BLOCK_SAMPLES.toDouble() * sr.toDouble()) /
                BsLocoRgModelContract.SAMPLE_RATE_HZ.toDouble(),
        ).toInt() + RESAMPLER_EMIT_MARGIN_FRAMES
        val halfUnreadCap = (stream.wetStemRingBuffer.unreadCapacityFrames() / 2).coerceAtLeast(1)
        return minOf(twoBlocksAtSourceRate, halfUnreadCap)
    }

    private fun handleStartSession(epoch: Long) {
        val stillWanted = lock.withLock {
            !shutdownRequested && sessionEpoch == epoch && anyLiveStreamWantsSessionLocked()
        }
        if (!stillWanted) return

        closeAllStreamsAndSharedSession()

        val diagStartNs = System.nanoTime()
        if (SeparationDiagnostics.enabled) {
            SeparationDiagnostics.event("WORKER_SESSION_START", "epoch=$epoch")
        }
        val resolveStartNs = System.nanoTime()
        val payload = try {
            runBlocking { modelSource.resolve() }
        } catch (t: Throwable) {
            val failureReason = (t as? SessionCreationException)?.reason
                ?: SessionCreationFailureReason.MODEL_FILE_MISSING
            failSessionInit(
                epoch = epoch,
                reason = failureReason,
                detail = t.message ?: t.javaClass.simpleName,
            )
            return
        }
        val resolveDoneNs = System.nanoTime()

        val createStartNs = System.nanoTime()
        val sessionResult = try {
            runBlocking {
                when (payload) {
                    is ResolvedModelPayload.FilePath ->
                        runtimeProvider.createSession(payload.file, numThreads = numCpuThreads)
                    is ResolvedModelPayload.InMemoryBytes ->
                        runtimeProvider.createSession(payload.bytes, numThreads = numCpuThreads)
                }
            }
        } catch (t: Throwable) {
            Result.failure(t)
        }

        val session = sessionResult.getOrElse { error ->
            val failureReason = (error as? SessionCreationException)?.reason
                ?: SessionCreationFailureReason.SESSION_INIT_FAILED
            failSessionInit(
                epoch = epoch,
                reason = failureReason,
                detail = error.message ?: error.javaClass.simpleName,
            )
            return
        }

        val pool = try {
            SharedInferenceSessionPool(delegate = session)
        } catch (t: Throwable) {
            runCatching { session.close() }
            failSessionInit(
                epoch = epoch,
                reason = SessionCreationFailureReason.SESSION_INIT_FAILED,
                detail = t.message ?: t.javaClass.simpleName,
            )
            return
        }

        val streamsToNotify: List<StreamHandle> = lock.withLock {
            if (shutdownRequested || sessionEpoch != epoch || !anyLiveStreamWantsSessionLocked()) {
                emptyList()
            } else {
                activeSessionPool = pool
                sharedSessionState = SessionState.READY
                streams.filter { !it.closed && it.wantsSession }
            }
        }

        if (streamsToNotify.isEmpty()) {
            runCatching { pool.close() }
            return
        }

        if (SeparationDiagnostics.enabled) {
            val readyNs = System.nanoTime()
            SeparationDiagnostics.event(
                "WORKER_SESSION_READY",
                "epoch=$epoch totalMs=${(readyNs - diagStartNs) / 1_000_000.0} " +
                    "resolveMs=${(resolveDoneNs - resolveStartNs) / 1_000_000.0} " +
                    "createSessionMs=${(readyNs - createStartNs) / 1_000_000.0}",
            )
        }
        for (stream in streamsToNotify) {
            stream.listener.onSessionReady()
        }
    }

    private fun failSessionInit(
        epoch: Long,
        reason: SessionCreationFailureReason,
        detail: String?,
    ) {
        val streamsToNotify: List<StreamHandle> = lock.withLock {
            if (shutdownRequested || sessionEpoch != epoch) {
                emptyList()
            } else {
                sharedSessionState = SessionState.IDLE
                val targets = streams.filter { !it.closed && it.wantsSession }
                for (s in targets) {
                    s.wantsSession = false
                    invalidateStreamGenerationLocked(s)
                }
                targets
            }
        }
        for (stream in streamsToNotify) {
            stream.listener.onSessionInitFailed(reason, detail)
        }
    }

    private fun handlePrepareStream(stream: StreamHandle, cmd: StreamCommand.PrepareStream) {
        try {
            if (cmd.generation != stream.generationCounter.get() || stream.closed || !stream.wantsSession) return
            val sessionPool = activeSessionPool ?: return
            val diagEnabled = SeparationDiagnostics.enabled
            val diagStartNs = if (diagEnabled) System.nanoTime() else 0L
            if (diagEnabled) {
                SeparationDiagnostics.event(
                    "WORKER_PREPARE_START",
                    "gen=${cmd.generation} queueMs=${(diagStartNs - cmd.enqueuedNs) / 1_000_000.0} " +
                        "historyFrames=${cmd.historyFrameCount} format=${cmd.format.sampleRateHz}Hz/${cmd.format.channelCount}ch",
                )
            }
            stream.diagProcessChunksLogged = 0

            if (stream.configuredFormat != cmd.format || stream.activeEngine == null) {
                stream.overloadTracker.reset()
                stream.listener.onPerformanceLoadUpdated(null)

                val validation = AudioFormatGate.validate(cmd.format)
                if (validation is AudioFormatValidationResult.Unsupported) {
                    closeStreamEngine(stream)
                    stream.listener.onFormatRejected(cmd.generation, validation.reason)
                    return
                }
                val supported = validation as AudioFormatValidationResult.Supported
                val pairCount = supported.plan.pairCount

                val existingEngine = stream.activeEngine
                val prevPairCount = existingEngine?.currentPlan?.pairCount
                val engine: CausalStreamingSeparationEngine = if (existingEngine != null && prevPairCount == pairCount) {
                    existingEngine
                } else {
                    closeStreamEngine(stream)
                    val leasedView = sessionPool.leaseSlots(owner = stream, pairCount = pairCount)
                    if (leasedView == null) {
                        stream.listener.onFormatRejected(
                            cmd.generation,
                            EngineFormatFailureReason.UNSUPPORTED_CHANNEL_COUNT,
                        )
                        return
                    }
                    CausalStreamingSeparationEngine(
                        session = leasedView,
                        closeSessionOnClose = false,
                        nanoTimeProvider = nanoTimeProvider,
                    ).also { stream.activeEngine = it }
                }

                when (val result = engine.reconfigure(cmd.format)) {
                    is AudioFormatValidationResult.Unsupported -> {
                        closeStreamEngine(stream)
                        stream.listener.onFormatRejected(cmd.generation, result.reason)
                        return
                    }

                    is AudioFormatValidationResult.Supported -> {
                        stream.configuredFormat = cmd.format
                    }
                }
            } else {
                stream.activeEngine?.reset()
            }

            val engine = stream.activeEngine ?: return
            if (cmd.historyInterleaved != null && cmd.historyFrameCount > 0) {
                engine.primeHistory(cmd.historyInterleaved, cmd.historyFrameCount)
            }
            stream.preparedGeneration = cmd.generation
            stream.preparedEngineGeneration = engine.currentGeneration()
            if (diagEnabled) {
                val doneNs = System.nanoTime()
                SeparationDiagnostics.event(
                    "WORKER_PREPARE_DONE",
                    "gen=${cmd.generation} totalMs=${(doneNs - diagStartNs) / 1_000_000.0} " +
                        "format=${cmd.format.sampleRateHz}Hz/${cmd.format.channelCount}ch",
                )
            }
        } catch (t: Throwable) {
            handleUnexpectedRuntimeFault(t)
        } finally {
            recycleInputBuffer(cmd.historyInterleaved)
        }
    }

    private fun handleProcessChunk(stream: StreamHandle, cmd: StreamCommand.ProcessChunk) {
        try {
            if (cmd.generation != stream.generationCounter.get() ||
                cmd.generation != stream.preparedGeneration ||
                stream.closed ||
                !stream.wantsSession
            ) {
                return
            }
            val engine = stream.activeEngine ?: return
            if (stream.configuredFormat == null) return

            val logChunk = SeparationDiagnostics.enabled && stream.diagProcessChunksLogged < 4
            val diagStartNs = if (logChunk) System.nanoTime() else 0L
            val chunkIndex = if (logChunk) ++stream.diagProcessChunksLogged else 0
            if (logChunk) {
                SeparationDiagnostics.event(
                    "WORKER_CHUNK_START",
                    "gen=${cmd.generation} #$chunkIndex queueMs=${(diagStartNs - cmd.enqueuedNs) / 1_000_000.0} " +
                        "frames=${cmd.frameCount}",
                )
            }
            val completed = engine.process(
                interleavedInput = cmd.interleavedInput,
                frameCount = cmd.frameCount,
                inputOffsetFrames = 0,
                expectedGeneration = stream.preparedEngineGeneration,
                playbackSpeed = cmd.playbackSpeed,
                onMetrics = { metrics -> onBlockMetrics(stream, cmd.generation, metrics, cmd.playbackSpeed) },
                onOutput = { vocal, accomp, outFrames ->
                    emitStemsToRing(stream, cmd.generation, vocal, accomp, outFrames)
                },
            )
            if (logChunk) {
                val doneNs = System.nanoTime()
                SeparationDiagnostics.event(
                    "WORKER_CHUNK_DONE",
                    "gen=${cmd.generation} #$chunkIndex completed=$completed " +
                        "workerMs=${(doneNs - diagStartNs) / 1_000_000.0} " +
                        "wetReady=${stream.wetStemRingBuffer.wetReadyCursor(cmd.generation)}",
                )
            }
        } catch (t: Throwable) {
            handleUnexpectedRuntimeFault(t)
        } finally {
            recycleInputBuffer(cmd.interleavedInput)
        }
    }

    private fun handleDrainEos(stream: StreamHandle, cmd: StreamCommand.DrainEos) {
        try {
            if (cmd.generation != stream.generationCounter.get() ||
                cmd.generation != stream.preparedGeneration ||
                stream.closed ||
                !stream.wantsSession
            ) {
                return
            }
            val engine = stream.activeEngine ?: return
            if (stream.configuredFormat == null) return

            val completed = engine.drainEos(
                expectedGeneration = stream.preparedEngineGeneration,
                playbackSpeed = cmd.playbackSpeed,
                onMetrics = { metrics -> onBlockMetrics(stream, cmd.generation, metrics, cmd.playbackSpeed) },
                onOutput = { vocal, accomp, outFrames ->
                    emitStemsToRing(stream, cmd.generation, vocal, accomp, outFrames)
                },
            )
            if (completed && cmd.generation == stream.generationCounter.get()) {
                stream.listener.onEosDrained(
                    cmd.generation,
                    stream.wetStemRingBuffer.wetReadyCursor(cmd.generation),
                )
            }
        } catch (t: Throwable) {
            handleUnexpectedRuntimeFault(t)
        }
    }

    private fun onBlockMetrics(
        stream: StreamHandle,
        generation: Long,
        metrics: BlockProcessMetrics,
        playbackSpeed: Float,
    ) {
        if (generation != stream.generationCounter.get()) return
        val overloaded = stream.overloadTracker.recordBlock(metrics, playbackSpeed)
        stream.listener.onPerformanceLoadUpdated(stream.overloadTracker.smoothedLoadPercent)
        if (overloaded) {
            stream.listener.onOverloadDetected(
                consecutiveCount = stream.overloadTracker.consecutiveOverloadCount,
                lastElapsedMs = metrics.elapsedMs,
                effectiveBudgetMs = stream.overloadTracker.lastEffectiveBudgetMs,
            )
        }
    }

    private fun emitStemsToRing(
        stream: StreamHandle,
        generation: Long,
        vocalInterleaved: FloatArray,
        accompInterleaved: FloatArray,
        frameCount: Int,
    ) {
        if (frameCount <= 0) return
        var backoffAttempts = 0
        while (generation == stream.generationCounter.get() && !shutdownRequested && !stream.closed && stream.wantsSession) {
            when (
                stream.wetStemRingBuffer.writeStems(
                    generation = generation,
                    vocalInterleaved = vocalInterleaved,
                    accompInterleaved = accompInterleaved,
                    frameCount = frameCount,
                )
            ) {
                WetStemRingBuffer.WriteStatus.WRITTEN -> {
                    stream.listener.onStemsProduced(
                        generation,
                        stream.wetStemRingBuffer.wetReadyCursor(generation),
                    )
                    return
                }

                WetStemRingBuffer.WriteStatus.STALE_GENERATION -> return
                WetStemRingBuffer.WriteStatus.BUFFER_FULL -> {
                    // Pre-scheduling freeFrames checks make BUFFER_FULL rare; keep any fallback wait
                    // tightly bounded in multi-stream mode so another active deck is never starved.
                    if (backoffAttempts++ >= MAX_MULTI_STREAM_RING_BACKOFF_ATTEMPTS &&
                        lock.withLock { streams.count { !it.closed && it.wantsSession } > 1 }
                    ) {
                        return
                    }
                    try {
                        Thread.sleep(RING_FULL_BACKOFF_MS)
                    } catch (_: InterruptedException) {
                        return
                    }
                }
            }
        }
    }

    private fun handleUnexpectedRuntimeFault(error: Throwable) {
        closeAllStreamsAndSharedSession()
        val streamsToNotify: List<StreamHandle> = lock.withLock {
            if (shutdownRequested) {
                emptyList()
            } else {
                sessionEpoch++
                sharedSessionState = SessionState.IDLE
                val active = streams.filter { !it.closed && it.wantsSession }
                for (s in active) {
                    s.wantsSession = false
                    invalidateStreamGenerationLocked(s)
                }
                active
            }
        }
        val detail = error.message ?: error.javaClass.simpleName
        for (stream in streamsToNotify) {
            stream.listener.onRuntimeFault(detail)
        }
    }

    private fun closeStreamEngine(stream: StreamHandle) {
        val engine = stream.activeEngine
        stream.activeEngine = null
        stream.configuredFormat = null
        stream.preparedGeneration = UNPREPARED_GENERATION
        stream.preparedEngineGeneration = 0L
        stream.overloadTracker.reset()
        stream.listener.onPerformanceLoadUpdated(null)
        if (engine != null) {
            runCatching { engine.close() }
        }
        activeSessionPool?.releaseSlots(stream)
    }

    private fun closeAllStreamsAndSharedSession() {
        val allStreams = lock.withLock { streams.toList() }
        for (stream in allStreams) {
            closeStreamEngine(stream)
        }
        val pool = activeSessionPool
        activeSessionPool = null
        if (pool != null) {
            runCatching { pool.close() }
        }
    }

    private fun purgeAllRemainingCommandsLocked() {
        for (stream in streams) {
            while (stream.commandQueue.isNotEmpty()) {
                when (val cmd = stream.commandQueue.removeFirst()) {
                    is StreamCommand.PrepareStream -> recycleInputBufferLocked(cmd.historyInterleaved)
                    is StreamCommand.ProcessChunk -> recycleInputBufferLocked(cmd.interleavedInput)
                    is StreamCommand.DrainEos -> Unit
                }
            }
        }
    }

    companion object {
        const val WORKER_THREAD_NAME: String = "Media3-SepWorker"

        /**
         * Urgent audio-DSP scheduling priority (`nice = -19`): high CFS weight relative to
         * 60-120 Hz UI/RenderThread (`-10`) prevents XNNPACK `pthreadpool` barrier convoys on
         * 4-core devices while the `availableProcessors - 1` thread cap keeps at least one core
         * free for ExoPlayer's audio thread and UI.
         */
        const val WORKER_THREAD_PRIORITY: Int = Process.THREAD_PRIORITY_URGENT_AUDIO
        const val DEFAULT_GRACE_RELEASE_DELAY_MS: Long = 15_000L
        const val DEFAULT_SHUTDOWN_TIMEOUT_MS: Long = 2_000L
        private const val MAX_POOLED_BUFFERS: Int = 16
        private const val RING_FULL_BACKOFF_MS: Long = 2L
        private const val BACKPRESSURE_POLL_NANOS: Long = 5_000_000L // 5 ms
        private const val MAX_MULTI_STREAM_RING_BACKOFF_ATTEMPTS: Int = 25 // 50 ms cap
        private const val RESAMPLER_EMIT_MARGIN_FRAMES: Int = 512
        private const val UNPREPARED_GENERATION: Long = -1L
        private val EMPTY_FLOATS = FloatArray(0)
    }
}
