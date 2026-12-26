package io.github.wluhwluh.separation.core.local

import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import java.io.File
import java.nio.file.Files
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class TfliteFlatBufferContractInspectorTest {

    private val testDirectory = Files.createTempDirectory("tflite-contract-test").toFile()

    @After
    fun removeTemporaryFiles() {
        testDirectory.deleteRecursively()
    }

    @Test
    fun `model with expected bs-locorg io and custom ops is compatible`() {
        assertEquals(
            TfliteModelCheckResult.Compatible,
            inspect(modelBytes()),
        )
    }

    @Test
    fun `random bytes have invalid format`() {
        assertInvalidFormat(ByteArray(16) { 0x7f.toByte() })
    }

    @Test
    fun `truncated flatbuffer has invalid format`() {
        val model = modelBytes()
        assertInvalidFormat(model.copyOf(model.size - 1))
    }

    @Test
    fun `missing model file is reported`() {
        assertEquals(
            TfliteModelCheckResult.MissingFile,
            TfliteFlatBufferContractInspector.inspect(File(testDirectory, "missing.tflite")),
        )
    }

    @Test
    fun `wrong input count does not match the contract`() {
        assertContractMismatch(
            modelBytes(inputShapes = expectedInputShapes.dropLast(1)),
        )
    }

    @Test
    fun `wrong output count does not match the contract`() {
        assertContractMismatch(
            modelBytes(outputShapes = expectedOutputShapes.dropLast(1)),
        )
    }

    @Test
    fun `legacy v2 env shape 1x8x128x4 is strictly rejected`() {
        assertContractMismatch(
            modelBytes(
                inputShapes = listOf(
                    BsLocoRgModelContract.INPUT_PACKED_SHAPE,
                    intArrayOf(1, 8, 128, 4), // legacy v2 env shape
                    intArrayOf(1, 221_184),
                ),
                outputShapes = listOf(
                    BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
                    intArrayOf(1, 221_184),
                ),
            ),
        )
    }

    @Test
    fun `wrong vocal output shape does not match the contract`() {
        assertContractMismatch(
            modelBytes(
                outputShapes = listOf(
                    intArrayOf(1, 8, 1024, 8),
                    expectedOutputShapes[1],
                ),
            ),
        )
    }

    @Test
    fun `non float32 io does not match the contract`() {
        assertContractMismatch(
            modelBytes(tensorTypes = listOf(0, 0, 0, 1, 0)),
        )
    }

    @Test
    fun `official preset model missing required custom ops is rejected`() {
        // Valid BS-LocoRG shapes & whitelisted builtins, but exported with --runtime-preset official.
        val officialBuiltinsOnly = listOf(
            OpSpec.builtin(0), // ADD
            OpSpec.builtin(3), // CONV_2D
            OpSpec.builtin(9), // FULLY_CONNECTED
            OpSpec.builtin(126), // BATCH_MATMUL
        )
        assertContractMismatch(modelBytes(opSpecs = officialBuiltinsOnly))

        // Only one of the two required custom ops present.
        val missingRope = officialBuiltinsOnly + OpSpec.custom(BsLocoRgModelContract.CUSTOM_OP_MINGRU_SCAN)
        assertContractMismatch(modelBytes(opSpecs = missingRope))

        val missingMinGru = officialBuiltinsOnly + OpSpec.custom(BsLocoRgModelContract.CUSTOM_OP_ROPE)
        assertContractMismatch(modelBytes(opSpecs = missingMinGru))

        // Empty operator_codes table.
        assertContractMismatch(modelBytes(opSpecs = emptyList()))
    }

    @Test
    fun `unknown custom op and unsupported builtin op are rejected`() {
        val unknownCustom = defaultOpSpecs + OpSpec.custom("UnsupportedCustomOp")
        assertContractMismatch(modelBytes(opSpecs = unknownCustom))

        // Builtin code 16 (LSTM) is not compiled into trimmed libbs_locorg_cpu.so.
        val unsupportedBuiltin = defaultOpSpecs + OpSpec.builtin(16)
        assertContractMismatch(modelBytes(opSpecs = unsupportedBuiltin))
    }

    /** Keeps malformed relative offsets outside the native CPU loading path. */
    @Test
    fun `out of bounds root table has invalid format`() {
        val model = modelBytes()
        model[0] = 0xff.toByte()
        model[1] = 0xff.toByte()
        model[2] = 0xff.toByte()
        model[3] = 0x7f.toByte()

        assertInvalidFormat(model)
    }

    @Test
    fun `legacy L0 model description or missing description is strictly rejected`() {
        assertContractMismatch(modelBytes(description = null))
        assertContractMismatch(modelBytes(description = "MLIR Converted."))
        assertContractMismatch(modelBytes(description = "causal-bs-locorg-v1;la=0"))
        assertContractMismatch(modelBytes(description = "causal-bs-locorg-v2;la=2"))
    }

    @Test
    fun `dynamic cache sizes 189184 147840 and 16384 are compatible`() {
        for (cacheShape in listOf(intArrayOf(1, 189_184), intArrayOf(1, 147_840), intArrayOf(1, 262_144), intArrayOf(1, 16_384), intArrayOf(1, 4, 4_096))) {
            assertEquals(
                TfliteModelCheckResult.Compatible,
                inspect(
                    modelBytes(
                        inputShapes = listOf(
                            BsLocoRgModelContract.INPUT_PACKED_SHAPE,
                            BsLocoRgModelContract.INPUT_ENV_SHAPE,
                            cacheShape,
                        ),
                        outputShapes = listOf(
                            BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
                            cacheShape,
                        ),
                    ),
                ),
            )
        }
    }

    @Test
    fun `mismatched input and output cache sizes do not match the contract`() {
        assertContractMismatch(
            modelBytes(
                inputShapes = listOf(
                    BsLocoRgModelContract.INPUT_PACKED_SHAPE,
                    BsLocoRgModelContract.INPUT_ENV_SHAPE,
                    intArrayOf(1, 147_840),
                ),
                outputShapes = listOf(
                    BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
                    intArrayOf(1, 131_072),
                ),
            ),
        )
    }

    @Test
    fun `empty zero or negative cache dimensions do not match the contract`() {
        for (badShape in listOf(intArrayOf(), intArrayOf(1, 0), intArrayOf(1, -1))) {
            assertContractMismatch(
                modelBytes(
                    inputShapes = listOf(
                        BsLocoRgModelContract.INPUT_PACKED_SHAPE,
                        BsLocoRgModelContract.INPUT_ENV_SHAPE,
                        badShape,
                    ),
                    outputShapes = listOf(
                        BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
                        badShape,
                    ),
                ),
            )
        }
    }

    @Test
    fun `cache exceeding 16M floats or overflowing int32 does not match the contract`() {
        for (oversizeShape in listOf(
            intArrayOf(1, BsLocoRgModelContract.MAX_CACHE_FLOAT_COUNT + 1),
            intArrayOf(65_536, 65_536),
        )) {
            assertContractMismatch(
                modelBytes(
                    inputShapes = listOf(
                        BsLocoRgModelContract.INPUT_PACKED_SHAPE,
                        BsLocoRgModelContract.INPUT_ENV_SHAPE,
                        oversizeShape,
                    ),
                    outputShapes = listOf(
                        BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
                        oversizeShape,
                    ),
                ),
            )
        }
    }

    @Test
    fun `non float32 cache tensor does not match the contract`() {
        assertContractMismatch(modelBytes(tensorTypes = listOf(0, 0, 1, 0, 0)))
        assertContractMismatch(modelBytes(tensorTypes = listOf(0, 0, 0, 0, 1)))
    }

    @Test
    fun `empty byte buffer has invalid format`() {
        val result = TfliteFlatBufferContractInspector.inspect(ByteArray(0))
        assertTrue("Expected invalid format, found $result", result is TfliteModelCheckResult.InvalidFormat)
    }

    private fun inspect(bytes: ByteArray): TfliteModelCheckResult {
        val modelFile = File(testDirectory, "model-${System.nanoTime()}.tflite")
        modelFile.writeBytes(bytes)
        val fileResult = TfliteFlatBufferContractInspector.inspect(modelFile)
        val bufferResult = TfliteFlatBufferContractInspector.inspect(bytes)
        assertEquals("File and ByteArray inspection diverged", fileResult, bufferResult)
        return fileResult
    }

    private fun assertInvalidFormat(bytes: ByteArray) {
        val result = inspect(bytes)
        assertTrue("Expected invalid format, found $result", result is TfliteModelCheckResult.InvalidFormat)
    }

    private fun assertContractMismatch(bytes: ByteArray) {
        val result = inspect(bytes)
        assertTrue("Expected contract mismatch, found $result", result is TfliteModelCheckResult.ContractMismatch)
    }

    private fun modelBytes(
        inputShapes: List<IntArray> = expectedInputShapes,
        outputShapes: List<IntArray> = expectedOutputShapes,
        tensorTypes: List<Int> = List(inputShapes.size + outputShapes.size) { 0 },
        opSpecs: List<OpSpec> = defaultOpSpecs,
        description: String? = BsLocoRgModelContract.REQUIRED_MODEL_DESCRIPTION,
    ): ByteArray {
        return FlatBufferFixtureBuilder(inputShapes, outputShapes, tensorTypes, opSpecs, description).build()
    }

    private val expectedInputShapes = listOf(
        BsLocoRgModelContract.INPUT_PACKED_SHAPE,
        BsLocoRgModelContract.INPUT_ENV_SHAPE,
        BsLocoRgModelContract.INPUT_CACHE_SHAPE,
    )

    private val expectedOutputShapes = listOf(
        BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE,
        BsLocoRgModelContract.OUTPUT_CACHE_SHAPE,
    )

    private val defaultOpSpecs = listOf(
        OpSpec.builtin(0),   // ADD
        OpSpec.builtin(3),   // CONV_2D
        OpSpec.builtin(6),   // DEQUANTIZE
        OpSpec.builtin(9),   // FULLY_CONNECTED
        OpSpec.builtin(18),  // MUL
        OpSpec.builtin(92),  // SQUARE
        OpSpec.builtin(126), // BATCH_MATMUL
        OpSpec.custom(BsLocoRgModelContract.CUSTOM_OP_MINGRU_SCAN),
        OpSpec.custom(BsLocoRgModelContract.CUSTOM_OP_ROPE),
    )

    private data class OpSpec(
        val builtinCode: Int,
        val customName: String? = null,
    ) {
        companion object {
            fun builtin(code: Int) = OpSpec(builtinCode = code, customName = null)
            fun custom(name: String) = OpSpec(builtinCode = BsLocoRgModelContract.BUILTIN_OP_CUSTOM, customName = name)
        }
    }

    /** Builds only the TFLite tables (`Model`, `OperatorCode`, `SubGraph`, `Tensor`) required by the inspector tests. */
    private class FlatBufferFixtureBuilder(
        private val inputShapes: List<IntArray>,
        private val outputShapes: List<IntArray>,
        private val tensorTypes: List<Int>,
        private val opSpecs: List<OpSpec>,
        private val description: String?,
    ) {
        private val bytes = ByteArray(8192)
        private var position = 8

        fun build(): ByteArray {
            bytes[4] = 'T'.code.toByte()
            bytes[5] = 'F'.code.toByte()
            bytes[6] = 'L'.code.toByte()
            bytes[7] = '3'.code.toByte()

            // Model: f0=version (absent), f1=operator_codes (@+4), f2=subgraphs (@+8), f3=description (@+12).
            val hasDesc = description != null
            val model = table(intArrayOf(0, 4, 8, if (hasDesc) 12 else 0), objectSize = 16)
            val opCodes = offsetVector(opSpecs.size)
            val subgraphs = offsetVector(1)
            putOffset(model + 4, opCodes.start)
            putOffset(model + 8, subgraphs.start)
            if (hasDesc) {
                putOffset(model + 12, writeString(description!!))
            }
            putInt(0, model)

            opSpecs.forEachIndexed { index, spec ->
                val hasCustom = spec.customName != null
                // OperatorCode: f0=deprecated_builtin_code (@+4), f1=custom_code (@+8), f2=version (absent), f3=builtin_code (@+12).
                val opTable = table(
                    fieldOffsets = intArrayOf(4, if (hasCustom) 8 else 0, 0, 12),
                    objectSize = 16,
                )
                putOffset(opCodes.data + index * 4, opTable)
                putByte(opTable + 4, if (spec.builtinCode <= 127) spec.builtinCode else 127)
                putInt(opTable + 12, spec.builtinCode)
                if (hasCustom) {
                    putOffset(opTable + 8, writeString(spec.customName!!))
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
                putByte(tensor + 8, tensorTypes[index])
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

        private fun putOffset(field: Int, target: Int) {
            putInt(field, target - field)
        }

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

        private fun putByte(offset: Int, value: Int) {
            bytes[offset] = value.toByte()
        }

        private fun align(alignment: Int) {
            while (position % alignment != 0) writeByte(0)
        }

        private data class Vector(
            val start: Int,
            val data: Int,
        )
    }
}
