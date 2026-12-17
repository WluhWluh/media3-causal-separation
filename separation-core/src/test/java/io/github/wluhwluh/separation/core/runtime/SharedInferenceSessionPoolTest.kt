package io.github.wluhwluh.separation.core.runtime

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class SharedInferenceSessionPoolTest {

    private class RecordingSession : SourceSeparationInferenceSession {
        override val actualCpuThreads: Int = 2
        var configureCount: Int = 0
        var capacity: Int = 1
        val ensureCapacityHistory = mutableListOf<Int>()
        var resetAllCount: Int = 0
        var closed: Boolean = false
        val slotStates = IntArray(SharedInferenceSessionPool.MAX_SLOT_CAPACITY)
        val resetSlotHistory = mutableListOf<Int>()
        val runSlotHistory = mutableListOf<Int>()

        override fun configurePairCount(pairCount: Int) {
            configureCount++
            capacity = pairCount
            slotStates.fill(0)
        }

        override fun ensurePairCapacity(minPairCount: Int) {
            ensureCapacityHistory.add(minPairCount)
            if (minPairCount > capacity) {
                for (i in capacity until minPairCount) {
                    slotStates[i] = 0
                }
                capacity = minPairCount
            }
        }

        override fun runPair(
            pairIndex: Int,
            packedInput: FloatArray,
            envInput: FloatArray,
            vocalOutput: FloatArray,
        ) {
            require(pairIndex in 0 until capacity) { "slot $pairIndex out of capacity $capacity" }
            runSlotHistory.add(pairIndex)
            slotStates[pairIndex] += 1
            vocalOutput[0] = (pairIndex * 100 + slotStates[pairIndex]).toFloat()
        }

        override fun resetPairCache(pairIndex: Int) {
            require(pairIndex in 0 until capacity) { "slot $pairIndex out of capacity $capacity" }
            resetSlotHistory.add(pairIndex)
            slotStates[pairIndex] = 0
        }

        override fun resetCaches() {
            resetAllCount++
            slotStates.fill(0)
        }

        override fun close() {
            closed = true
        }
    }

    @Test
    fun startsAtSingleSlotAndGrowsOnDemandWithoutDisturbingWarmCaches() {
        val delegate = RecordingSession()
        val pool = SharedInferenceSessionPool(delegate)
        assertEquals(0, delegate.configureCount)
        assertEquals(1, pool.allocatedSlotCapacity)
        assertEquals(listOf(1), delegate.ensureCapacityHistory)

        val ownerA = Any()
        val ownerB = Any()
        val viewA = pool.leaseSlots(ownerA, pairCount = 1)
        assertNotNull(viewA)
        assertEquals(1, pool.allocatedSlotCapacity)
        assertEquals(1, pool.occupiedSlotCount)

        val dummyPacked = FloatArray(NativeCpuInferenceSession.PACKED_FLOAT_COUNT)
        val dummyEnv = FloatArray(NativeCpuInferenceSession.ENV_FLOAT_COUNT)
        val outA = FloatArray(NativeCpuInferenceSession.VOCAL_FLOAT_COUNT)
        val outB = FloatArray(NativeCpuInferenceSession.VOCAL_FLOAT_COUNT)

        // Advance slot 0 cache state twice on owner A.
        viewA!!.runPair(0, dummyPacked, dummyEnv, outA)
        viewA.runPair(0, dummyPacked, dummyEnv, outA)
        assertEquals(2, delegate.slotStates[0])

        // Owner B leases 3 slots (5.1 track) while owner A is hot: grows non-destructively 1 -> 4
        // via ensurePairCapacity, never calls configurePairCount, and keeps slot 0 intact.
        val viewB = pool.leaseSlots(ownerB, pairCount = 3)
        assertNotNull(viewB)
        assertEquals(0, delegate.configureCount)
        assertEquals(4, pool.allocatedSlotCapacity)
        assertEquals(4, pool.occupiedSlotCount)
        assertEquals(0, pool.freeSlotCount)
        assertEquals(listOf(1, 4), delegate.ensureCapacityHistory)
        assertEquals("Owner A's recurrent cache must remain intact across growth", 2, delegate.slotStates[0])

        viewB!!.configurePairCount(3) // Resets ONLY owner B's 3 slots.
        viewB.ensurePairCapacity(2)
        viewB.runPair(0, dummyPacked, dummyEnv, outB)
        viewB.runPair(2, dummyPacked, dummyEnv, outB)
        assertEquals(2, delegate.slotStates[0])
        assertEquals(1, delegate.slotStates[1])
        assertEquals(1, delegate.slotStates[3])

        // Resetting owner B leaves owner A untouched.
        viewB.resetCaches()
        assertEquals(2, delegate.slotStates[0])
        assertEquals(0, delegate.slotStates[1])
        assertEquals(0, delegate.slotStates[3])

        // Closing a sliced view does not close the shared underlying session.
        viewB.close()
        assertEquals(false, delegate.closed)

        // Releasing owner B frees its slots for reuse without further native growth.
        pool.releaseSlots(ownerB)
        assertEquals(1, pool.occupiedSlotCount)
        assertEquals(3, pool.freeSlotCount)

        val ownerC = Any()
        val viewC = pool.leaseSlots(ownerC, pairCount = 2)
        assertNotNull(viewC)
        assertEquals(4, pool.allocatedSlotCapacity)
        assertEquals(listOf(1, 4), delegate.ensureCapacityHistory)
        assertEquals(3, pool.occupiedSlotCount)
        assertEquals(2, delegate.slotStates[0])

        pool.close()
        assertTrue(delegate.closed)
    }

    @Test
    fun exceedingPhysicalSlotCapReturnsNullWithoutWipingLiveCaches() {
        val delegate = RecordingSession()
        val pool = SharedInferenceSessionPool(delegate)
        val ownerA = Any()
        val ownerB = Any()

        val viewA = pool.leaseSlots(ownerA, pairCount = 16)
        assertNotNull(viewA)
        assertEquals(16, pool.allocatedSlotCapacity)
        delegate.slotStates[0] = 9
        delegate.slotStates[15] = 7

        // Requesting 9 more slots exceeds MAX_SLOT_CAPACITY (24) while ownerA is active.
        assertNull(pool.leaseSlots(ownerB, pairCount = 9))
        assertEquals(0, delegate.configureCount)
        assertEquals(16, pool.allocatedSlotCapacity)
        assertEquals(9, delegate.slotStates[0])
        assertEquals(7, delegate.slotStates[15])

        // Requesting the exact remaining 8 slots succeeds and leaves ownerA warm.
        val viewB = pool.leaseSlots(ownerB, pairCount = 8)
        assertNotNull(viewB)
        assertEquals(24, pool.allocatedSlotCapacity)
        assertEquals(24, pool.occupiedSlotCount)
        assertEquals(9, delegate.slotStates[0])
        assertEquals(7, delegate.slotStates[15])

        // Once ownerA releases, ownerB keeps its slots and 16 become available for reuse.
        pool.releaseSlots(ownerA)
        assertEquals(8, pool.occupiedSlotCount)
        assertEquals(16, pool.freeSlotCount)

        pool.close()
    }
}
