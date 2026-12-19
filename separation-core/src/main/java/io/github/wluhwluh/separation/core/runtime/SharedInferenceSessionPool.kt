package io.github.wluhwluh.separation.core.runtime

import io.github.wluhwluh.separation.core.dsp.AudioFormatGate
import java.nio.ByteBuffer

/**
 * Isolated [SourceSeparationInferenceSession] slice mapped onto a dedicated subset of slots inside
 * a shared [SourceSeparationInferenceSession].
 *
 * Why this exists: mapping each concurrent stream to disjoint slot indices lets multiple
 * [io.github.wluhwluh.separation.core.dsp.CausalStreamingSeparationEngine] instances share one
 * native interpreter, one model weight allocation, and one XNNPACK thread pool without disturbing
 * another active stream's recurrent cache or native DSP state on reset or release.
 */
class SlicedInferenceSessionView internal constructor(
    private val delegate: SourceSeparationInferenceSession,
    private val leasedSlots: IntArray,
) : SourceSeparationInferenceSession, NativeBlockDspSession {

    private val nativeDelegate: NativeBlockDspSession? = delegate as? NativeBlockDspSession

    override val supportsNativeBlockDsp: Boolean
        get() = nativeDelegate?.supportsNativeBlockDsp == true

    val leasedSlotCount: Int
        get() = leasedSlots.size

    internal fun slotIndicesCopy(): IntArray = leasedSlots.copyOf()

    override val actualCpuThreads: Int
        get() = delegate.actualCpuThreads

    override fun configurePairCount(pairCount: Int) {
        require(pairCount == leasedSlots.size) {
            "SlicedInferenceSessionView leased ${leasedSlots.size} slots, got configurePairCount($pairCount)"
        }
        resetCaches()
    }

    override fun ensurePairCapacity(minPairCount: Int) {
        require(minPairCount in 1..leasedSlots.size) {
            "SlicedInferenceSessionView leased ${leasedSlots.size} slots, got ensurePairCapacity($minPairCount)"
        }
    }

    override fun runPair(
        pairIndex: Int,
        packedInput: FloatArray,
        envInput: FloatArray,
        vocalOutput: FloatArray,
    ) {
        require(pairIndex in leasedSlots.indices) {
            "pairIndex $pairIndex out of leased range 0 until ${leasedSlots.size}"
        }
        delegate.runPair(leasedSlots[pairIndex], packedInput, envInput, vocalOutput)
    }

    override fun primePairHistory44kDirect(
        pairIndex: Int,
        stereoInDirect: ByteBuffer,
        inputOffsetFrames: Int,
        frameCount: Int,
    ) {
        require(pairIndex in leasedSlots.indices) {
            "pairIndex $pairIndex out of leased range 0 until ${leasedSlots.size}"
        }
        checkNotNull(nativeDelegate) { "Underlying session does not support native block DSP" }
            .primePairHistory44kDirect(leasedSlots[pairIndex], stereoInDirect, inputOffsetFrames, frameCount)
    }

    override fun processPairBlock44kDirect(
        pairIndex: Int,
        stereoInDirect: ByteBuffer,
        vocalOutDirect: ByteBuffer,
        accompOutDirect: ByteBuffer?,
    ): Boolean {
        require(pairIndex in leasedSlots.indices) {
            "pairIndex $pairIndex out of leased range 0 until ${leasedSlots.size}"
        }
        return checkNotNull(nativeDelegate) { "Underlying session does not support native block DSP" }
            .processPairBlock44kDirect(leasedSlots[pairIndex], stereoInDirect, vocalOutDirect, accompOutDirect)
    }

    override fun createNativeResampler(
        inSampleRateHz: Int,
        outSampleRateHz: Int,
        channelCount: Int,
    ): StreamingResampler? {
        return nativeDelegate?.createNativeResampler(inSampleRateHz, outSampleRateHz, channelCount)
    }

    override fun resetPairCache(pairIndex: Int) {
        require(pairIndex in leasedSlots.indices) {
            "pairIndex $pairIndex out of leased range 0 until ${leasedSlots.size}"
        }
        delegate.resetPairCache(leasedSlots[pairIndex])
    }

    override fun resetCaches() {
        for (slot in leasedSlots) {
            delegate.resetPairCache(slot)
        }
    }

    override fun close() {
        // Shared underlying session lifecycle is owned by SharedInferenceSessionPool.
    }
}

/**
 * Single-threaded, dynamically growing slot allocator sharing one
 * [SourceSeparationInferenceSession] across one or more concurrent streaming engines (single-deck
 * playback uses 1 slot; dual-deck crossfades, multi-channel tracks, and dynamic player handoffs
 * grow on demand up to [MAX_SLOT_CAPACITY]).
 *
 * Must be accessed sequentially on the same worker thread that owns [delegate].
 */
class SharedInferenceSessionPool(
    private val delegate: SourceSeparationInferenceSession,
    initialSlotCapacity: Int = DEFAULT_INITIAL_SLOT_CAPACITY,
) : AutoCloseable {

    private var allocatedCapacity: Int = initialSlotCapacity.coerceIn(MIN_SLOT_CAPACITY, MAX_SLOT_CAPACITY)
    private val slotOwners = arrayOfNulls<Any>(MAX_SLOT_CAPACITY)
    private val ownerLeases = LinkedHashMap<Any, SlicedInferenceSessionView>()
    private var closed: Boolean = false

    init {
        delegate.ensurePairCapacity(allocatedCapacity)
    }

    val actualCpuThreads: Int
        get() = delegate.actualCpuThreads

    val allocatedSlotCapacity: Int
        get() = allocatedCapacity

    val occupiedSlotCount: Int
        get() {
            var count = 0
            for (i in 0 until allocatedCapacity) {
                if (slotOwners[i] != null) count++
            }
            return count
        }

    val freeSlotCount: Int
        get() = (allocatedCapacity - occupiedSlotCount).coerceAtLeast(0)

    /**
     * Leases [pairCount] disjoint recurrent-cache slots for [owner] and returns a
     * [SlicedInferenceSessionView] bound to those slots, growing the underlying native slot table
     * non-destructively via [SourceSeparationInferenceSession.ensurePairCapacity] whenever needed.
     *
     * Returns `null` only if satisfying [pairCount] would exceed the native [MAX_SLOT_CAPACITY]
     * (`24` channel pairs) across currently active owners.
     *
     * If [owner] already holds an exact [pairCount] lease, those slots are reset individually and
     * reused without altering any other owner's state.
     */
    fun leaseSlots(owner: Any, pairCount: Int): SlicedInferenceSessionView? {
        check(!closed) { "SharedInferenceSessionPool is already closed" }
        require(pairCount in MIN_SLOT_CAPACITY..MAX_SLOT_CAPACITY) {
            "pairCount must be in $MIN_SLOT_CAPACITY..$MAX_SLOT_CAPACITY, got $pairCount"
        }

        val existing = ownerLeases[owner]
        if (existing != null && existing.leasedSlotCount == pairCount) {
            existing.resetCaches()
            return existing
        }

        // Release any previous lease owned by the same caller before allocating the new width.
        if (existing != null) {
            releaseSlots(owner)
        }

        var chosen = findFreeSlots(pairCount)
        if (chosen == null) {
            val neededCapacity = occupiedSlotCount + pairCount
            if (neededCapacity > MAX_SLOT_CAPACITY) {
                return null
            }
            // Grow lazily without clearing live slots so concurrent decks keep warm caches.
            delegate.ensurePairCapacity(neededCapacity)
            allocatedCapacity = maxOf(allocatedCapacity, neededCapacity)
            chosen = findFreeSlots(pairCount)
        }
        val slots = chosen ?: return null
        for (slot in slots) {
            slotOwners[slot] = owner
            delegate.resetPairCache(slot)
        }
        val view = SlicedInferenceSessionView(delegate = delegate, leasedSlots = slots)
        ownerLeases[owner] = view
        return view
    }

    /** Releases all slots leased by [owner] without disturbing any other active stream. */
    fun releaseSlots(owner: Any) {
        ownerLeases.remove(owner)
        for (i in 0 until MAX_SLOT_CAPACITY) {
            if (slotOwners[i] === owner) {
                slotOwners[i] = null
            }
        }
    }

    override fun close() {
        if (closed) return
        closed = true
        ownerLeases.clear()
        slotOwners.fill(null)
        delegate.close()
    }

    private fun findFreeSlots(pairCount: Int): IntArray? {
        val result = IntArray(pairCount)
        var found = 0
        for (i in 0 until allocatedCapacity) {
            if (slotOwners[i] == null) {
                result[found++] = i
                if (found == pairCount) return result
            }
        }
        return null
    }

    companion object {
        const val MIN_SLOT_CAPACITY: Int = 1
        const val MAX_SLOT_CAPACITY: Int = AudioFormatGate.MAX_CHANNEL_COUNT // 24
        const val DEFAULT_INITIAL_SLOT_CAPACITY: Int = MIN_SLOT_CAPACITY
    }
}
