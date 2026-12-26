package io.github.wluhwluh.separation.core.local

import io.github.wluhwluh.separation.core.model.BsLocoRgModelContract
import java.io.File
import java.io.IOException
import java.io.RandomAccessFile
import java.nio.charset.StandardCharsets

sealed interface TfliteModelCheckResult {
    data object Compatible : TfliteModelCheckResult
    data object MissingFile : TfliteModelCheckResult

    data class InvalidFormat(
        /** Technical detail for logs and diagnostics. */
        val diagnostic: String,
    ) : TfliteModelCheckResult

    data class ContractMismatch(
        /** Technical detail for logs and diagnostics. */
        val diagnostic: String,
    ) : TfliteModelCheckResult
}

/**
 * Reads TFLite FlatBuffer I/O shapes and operator-code tables before the native CPU runtime
 * enters its model-loading path, rejecting legacy `v2` (`[1, 8, 128, 4]`), `--runtime-preset
 * official` (missing custom fused ops), and unsupported third-party models with a clear
 * [TfliteModelCheckResult.ContractMismatch].
 */
object TfliteFlatBufferContractInspector {

    fun inspect(modelFile: File): TfliteModelCheckResult {
        if (!modelFile.exists()) return TfliteModelCheckResult.MissingFile
        if (!modelFile.isFile) {
            return TfliteModelCheckResult.InvalidFormat("Model path is not a file")
        }

        return try {
            RandomAccessFile(modelFile, "r").use { file ->
                FlatBufferReader(RandomAccessFileBinarySource(file)).inspect()
            }
        } catch (exception: InvalidTfliteFlatBuffer) {
            TfliteModelCheckResult.InvalidFormat(
                exception.message ?: "Malformed TFLite FlatBuffer",
            )
        } catch (exception: IOException) {
            if (modelFile.exists()) {
                TfliteModelCheckResult.InvalidFormat("Unable to read model file")
            } else {
                TfliteModelCheckResult.MissingFile
            }
        }
    }

    fun inspect(modelBytes: ByteArray): TfliteModelCheckResult {
        if (modelBytes.isEmpty()) {
            return TfliteModelCheckResult.InvalidFormat("Model byte buffer is empty")
        }
        return try {
            FlatBufferReader(ByteArrayBinarySource(modelBytes)).inspect()
        } catch (exception: InvalidTfliteFlatBuffer) {
            TfliteModelCheckResult.InvalidFormat(
                exception.message ?: "Malformed TFLite FlatBuffer",
            )
        }
    }

    private interface BinarySource {
        val length: Long
        fun readBytes(offset: Int, count: Int): ByteArray
        fun intAt(offset: Int): Int
        fun unsignedShortAt(offset: Int): Int
        fun byteAt(offset: Int): Int
    }

    private class RandomAccessFileBinarySource(
        private val file: RandomAccessFile,
    ) : BinarySource {
        override val length: Long = file.length()

        override fun readBytes(offset: Int, count: Int): ByteArray {
            val bytes = ByteArray(count)
            file.seek(offset.toLong())
            file.readFully(bytes)
            return bytes
        }

        override fun intAt(offset: Int): Int {
            file.seek(offset.toLong())
            return Integer.reverseBytes(file.readInt())
        }

        override fun unsignedShortAt(offset: Int): Int {
            file.seek(offset.toLong())
            return file.readUnsignedByte() or (file.readUnsignedByte() shl 8)
        }

        override fun byteAt(offset: Int): Int {
            file.seek(offset.toLong())
            return file.readUnsignedByte()
        }
    }

    private class ByteArrayBinarySource(
        private val data: ByteArray,
    ) : BinarySource {
        override val length: Long = data.size.toLong()

        override fun readBytes(offset: Int, count: Int): ByteArray =
            data.copyOfRange(offset, offset + count)

        override fun intAt(offset: Int): Int =
            (data[offset].toInt() and 0xff) or
                ((data[offset + 1].toInt() and 0xff) shl 8) or
                ((data[offset + 2].toInt() and 0xff) shl 16) or
                ((data[offset + 3].toInt() and 0xff) shl 24)

        override fun unsignedShortAt(offset: Int): Int =
            (data[offset].toInt() and 0xff) or
                ((data[offset + 1].toInt() and 0xff) shl 8)

        override fun byteAt(offset: Int): Int = data[offset].toInt() and 0xff
    }

    private class FlatBufferReader(
        private val source: BinarySource,
    ) {
        private val fileLength = source.length

        fun inspect(): TfliteModelCheckResult {
            if (fileLength < 8L) invalid("File is shorter than a TFLite header")
            if (
                byteAt(4) != 'T'.code ||
                byteAt(5) != 'F'.code ||
                byteAt(6) != 'L'.code ||
                byteAt(7) != '3'.code
            ) {
                invalid("Missing TFL3 identifier")
            }

            val rootTable = checkedOffset(uintAt(0))
            val subgraphs = vector(rootTable, 2)
                ?: return TfliteModelCheckResult.ContractMismatch("Model has no subgraphs")
            if (subgraphs.size == 0) {
                return TfliteModelCheckResult.ContractMismatch("Model has no subgraphs")
            }

            val subgraph = tableAt(subgraphs, 0)
            val inputs = vector(subgraph, 1)
                ?: return TfliteModelCheckResult.ContractMismatch("Subgraph has no inputs")
            val outputs = vector(subgraph, 2)
                ?: return TfliteModelCheckResult.ContractMismatch("Subgraph has no outputs")

            if (inputs.size != BsLocoRgModelContract.INPUT_COUNT) {
                return TfliteModelCheckResult.ContractMismatch(
                    "Expected ${BsLocoRgModelContract.INPUT_COUNT} inputs, found ${inputs.size}",
                )
            }
            if (outputs.size != BsLocoRgModelContract.OUTPUT_COUNT) {
                return TfliteModelCheckResult.ContractMismatch(
                    "Expected ${BsLocoRgModelContract.OUTPUT_COUNT} outputs, found ${outputs.size}",
                )
            }

            val tensors = vector(subgraph, 0) ?: invalid("Subgraph has no tensor table")

            checkFixedFloatTensor("input", inputs, 0, tensors, BsLocoRgModelContract.INPUT_PACKED_SHAPE)?.let {
                return it
            }
            checkFixedFloatTensor("input", inputs, 1, tensors, BsLocoRgModelContract.INPUT_ENV_SHAPE)?.let {
                return it
            }
            checkFixedFloatTensor("output", outputs, 0, tensors, BsLocoRgModelContract.OUTPUT_VOCAL_SHAPE)?.let {
                return it
            }

            val inputCacheCount = inspectDynamicCacheTensor("input", inputs, 2, tensors)
                .getOrElse { return it }
            val outputCacheCount = inspectDynamicCacheTensor("output", outputs, 1, tensors)
                .getOrElse { return it }

            if (inputCacheCount != outputCacheCount) {
                return TfliteModelCheckResult.ContractMismatch(
                    "Cache tensor element count mismatch: input[2]=$inputCacheCount, output[1]=$outputCacheCount",
                )
            }

            inspectOperatorCodes(rootTable)?.let { return it }
            inspectModelDescription(rootTable)?.let { return it }

            return TfliteModelCheckResult.Compatible
        }

        private fun inspectModelDescription(rootTable: Int): TfliteModelCheckResult.ContractMismatch? {
            // TFLite schema.fbs root `Model` table:
            // field 0 = version, field 1 = operator_codes, field 2 = subgraphs, field 3 = description.
            val description = readStringField(rootTable, 3)
            if (description == null || !description.contains(BsLocoRgModelContract.REQUIRED_MODEL_DESCRIPTION)) {
                return TfliteModelCheckResult.ContractMismatch(
                    "Model.description must contain '${BsLocoRgModelContract.REQUIRED_MODEL_DESCRIPTION}', " +
                        "found '${description ?: "<empty>"}' (legacy L=0 causal-bs-locorg-v1 models are incompatible)",
                )
            }
            return null
        }

        private fun inspectOperatorCodes(rootTable: Int): TfliteModelCheckResult.ContractMismatch? {
            val opCodes = vector(rootTable, 1)
                ?: return TfliteModelCheckResult.ContractMismatch(
                    "Model has no operator_codes table (missing required BS-LocoRG custom ops)",
                )
            if (opCodes.size == 0) {
                return TfliteModelCheckResult.ContractMismatch(
                    "Model operator_codes table is empty (missing required BS-LocoRG custom ops)",
                )
            }

            val foundCustomOps = HashSet<String>(4)
            for (i in 0 until opCodes.size) {
                val opCodeTable = tableAt(opCodes, i)
                // OperatorCode vtable: field 0 = deprecated_builtin_code (int8),
                // field 1 = custom_code (string), field 2 = version (int32),
                // field 3 = builtin_code (int32).
                val depField = tableField(opCodeTable, 0, 1)
                val depCode = if (depField != null) byteAt(depField).toByte().toInt() else 0
                val bcField = tableField(opCodeTable, 3, 4)
                val builtinCode = if (bcField != null) intAt(bcField) else 0
                val effectiveCode = maxOf(builtinCode, depCode)

                if (effectiveCode == BsLocoRgModelContract.BUILTIN_OP_CUSTOM) {
                    val customName = readStringField(opCodeTable, 1)
                    if (customName.isNullOrEmpty()) {
                        return TfliteModelCheckResult.ContractMismatch(
                            "OperatorCode[$i] is CUSTOM without a custom_code name",
                        )
                    }
                    if (customName !in BsLocoRgModelContract.REQUIRED_CUSTOM_OPS) {
                        return TfliteModelCheckResult.ContractMismatch(
                            "Unsupported custom operator '$customName' (allowed: ${BsLocoRgModelContract.REQUIRED_CUSTOM_OPS.sorted()})",
                        )
                    }
                    foundCustomOps.add(customName)
                } else if (effectiveCode !in BsLocoRgModelContract.ALLOWED_BUILTIN_OP_CODES) {
                    return TfliteModelCheckResult.ContractMismatch(
                        "Unsupported TFLite builtin operator code $effectiveCode at operator_codes[$i]",
                    )
                }
            }

            val missing = BsLocoRgModelContract.REQUIRED_CUSTOM_OPS - foundCustomOps
            if (missing.isNotEmpty()) {
                return TfliteModelCheckResult.ContractMismatch(
                    "Model is missing required BS-LocoRG custom runtime ops: ${missing.sorted()} " +
                        "(export with --runtime-preset custom)",
                )
            }
            return null
        }

        private fun checkFixedFloatTensor(
            kind: String,
            indices: Vector,
            index: Int,
            tensors: Vector,
            expectedShape: IntArray,
        ): TfliteModelCheckResult.ContractMismatch? {
            val shape = readFloat32TensorShape(kind, indices, index, tensors)
                .getOrElse { return it }

            if (shape.size != expectedShape.size) {
                return TfliteModelCheckResult.ContractMismatch(
                    "$kind[$index] expected shape ${expectedShape.contentToString()}, " +
                        "found rank ${shape.size}",
                )
            }

            expectedShape.forEachIndexed { dimension, expectedSize ->
                val actualSize = intAt(vectorElement(shape, dimension))
                if (actualSize != expectedSize) {
                    return TfliteModelCheckResult.ContractMismatch(
                        "$kind[$index] dim[$dimension] expected $expectedSize, got $actualSize",
                    )
                }
            }
            return null
        }

        private fun inspectDynamicCacheTensor(
            kind: String,
            indices: Vector,
            index: Int,
            tensors: Vector,
        ): CacheCountOutcome {
            val shape = readFloat32TensorShape(kind, indices, index, tensors)
                .getOrElse { return CacheCountOutcome.Mismatch(it) }
            if (shape.size <= 0) {
                return CacheCountOutcome.Mismatch(
                    TfliteModelCheckResult.ContractMismatch("$kind[$index] cache tensor has empty shape"),
                )
            }

            val maxElements = BsLocoRgModelContract.MAX_CACHE_FLOAT_COUNT.toLong()
            var elementCount = 1L
            for (dimension in 0 until shape.size) {
                val dimSize = intAt(vectorElement(shape, dimension))
                if (dimSize <= 0) {
                    return CacheCountOutcome.Mismatch(
                        TfliteModelCheckResult.ContractMismatch(
                            "$kind[$index] dim[$dimension] must be positive, got $dimSize",
                        ),
                    )
                }
                if (elementCount > maxElements / dimSize.toLong()) {
                    return CacheCountOutcome.Mismatch(
                        TfliteModelCheckResult.ContractMismatch(
                            "$kind[$index] cache size exceeds limit $maxElements floats",
                        ),
                    )
                }
                elementCount *= dimSize.toLong()
            }
            return CacheCountOutcome.Valid(elementCount)
        }

        private fun readFloat32TensorShape(
            kind: String,
            indices: Vector,
            index: Int,
            tensors: Vector,
        ): ShapeOutcome {
            val tensorIndex = intAt(vectorElement(indices, index))
            if (tensorIndex < 0 || tensorIndex >= tensors.size) {
                invalid("$kind[$index] references an invalid tensor")
            }

            val tensor = tableAt(tensors, tensorIndex)
            val typeField = tableField(tensor, 1, 1)
            val tensorType = if (typeField == null) 0 else byteAt(typeField)
            if (tensorType != 0) {
                return ShapeOutcome.Mismatch(
                    TfliteModelCheckResult.ContractMismatch(
                        "$kind[$index] must use FLOAT32, found type $tensorType",
                    ),
                )
            }

            val shape = vector(tensor, 0)
                ?: return ShapeOutcome.Mismatch(
                    TfliteModelCheckResult.ContractMismatch("$kind[$index] has no shape"),
                )
            return ShapeOutcome.Valid(shape)
        }

        private fun readStringField(table: Int, fieldIndex: Int): String? {
            val field = tableField(table, fieldIndex, 4) ?: return null
            val strStart = relativeTarget(field)
            val length = uintAt(strStart)
            if (length > MAX_CUSTOM_OP_NAME_BYTES) {
                invalid("FlatBuffer string exceeds safe length limit")
            }
            val dataStart = checkedOffset(strStart.toLong() + 4L)
            val lenInt = length.toInt()
            requireRange(dataStart, lenInt)
            val bytes = source.readBytes(dataStart, lenInt)
            return String(bytes, StandardCharsets.UTF_8)
        }

        private fun vector(table: Int, fieldIndex: Int): Vector? {
            val field = tableField(table, fieldIndex, 4) ?: return null
            val vector = relativeTarget(field)
            val size = uintAt(vector)
            if (size > Int.MAX_VALUE) invalid("Vector is too large")

            val data = checkedOffset(vector.toLong() + 4L)
            val byteLength = size * 4L
            if (byteLength > fileLength - data.toLong()) {
                invalid("Vector extends past the end of the file")
            }

            return Vector(data, size.toInt())
        }

        private fun tableAt(vector: Vector, index: Int): Int {
            return tableAt(vectorElement(vector, index))
        }

        private fun tableAt(offset: Int): Int {
            val table = relativeTarget(offset)
            validateTable(table)
            return table
        }

        private fun validateTable(table: Int): Pair<Int, Int> {
            requireRange(table, 4)
            val distance = intAt(table)
            if (distance == 0) invalid("Table has no vtable")
            val vtable = checkedOffset(table.toLong() - distance.toLong())
            requireRange(vtable, 4)
            val vtableSize = unsignedShortAt(vtable)
            val tableSize = unsignedShortAt(vtable + 2)
            if (vtableSize < 4 || vtableSize % 2 != 0 || tableSize < 4) {
                invalid("Invalid table or vtable size")
            }
            requireRange(vtable, vtableSize)
            requireRange(table, tableSize)
            return vtable to tableSize
        }

        private fun tableField(
            table: Int,
            fieldIndex: Int,
            fieldSize: Int,
        ): Int? {
            val (vtable, tableSize) = validateTable(table)
            val vtableSize = unsignedShortAt(vtable)

            val entry = 4 + fieldIndex * 2
            if (entry + 2 > vtableSize) return null

            val fieldOffset = unsignedShortAt(vtable + entry)
            if (fieldOffset == 0) return null
            if (fieldOffset < 4 || fieldOffset > tableSize - fieldSize) {
                invalid("Table field extends past its object")
            }

            return checkedOffset(table.toLong() + fieldOffset)
        }

        private fun vectorElement(vector: Vector, index: Int): Int {
            if (index < 0 || index >= vector.size) invalid("Vector index is out of bounds")
            return checkedOffset(vector.data.toLong() + index.toLong() * 4L)
        }

        private fun relativeTarget(offset: Int): Int {
            return checkedOffset(offset.toLong() + uintAt(offset))
        }

        private fun intAt(offset: Int): Int {
            requireRange(offset, 4)
            return source.intAt(offset)
        }

        private fun uintAt(offset: Int): Long {
            return intAt(offset).toLong() and 0xffff_ffffL
        }

        private fun unsignedShortAt(offset: Int): Int {
            requireRange(offset, 2)
            return source.unsignedShortAt(offset)
        }

        private fun byteAt(offset: Int): Int {
            requireRange(offset, 1)
            return source.byteAt(offset)
        }

        private fun requireRange(offset: Int, size: Int) {
            if (offset < 0 || size < 0 || offset.toLong() > fileLength - size.toLong()) {
                invalid("FlatBuffer offset is out of bounds")
            }
        }

        private fun checkedOffset(offset: Long): Int {
            if (offset < 0L || offset > Int.MAX_VALUE) {
                invalid("FlatBuffer offset is out of range")
            }
            return offset.toInt()
        }

        private fun invalid(message: String): Nothing {
            throw InvalidTfliteFlatBuffer(message)
        }

        private data class Vector(
            val data: Int,
            val size: Int,
        )

        private sealed interface ShapeOutcome {
            data class Valid(val vector: Vector) : ShapeOutcome
            data class Mismatch(val error: TfliteModelCheckResult.ContractMismatch) : ShapeOutcome
        }

        private inline fun ShapeOutcome.getOrElse(
            onMismatch: (TfliteModelCheckResult.ContractMismatch) -> Nothing,
        ): Vector = when (this) {
            is ShapeOutcome.Valid -> vector
            is ShapeOutcome.Mismatch -> onMismatch(error)
        }

        private sealed interface CacheCountOutcome {
            data class Valid(val count: Long) : CacheCountOutcome
            data class Mismatch(val error: TfliteModelCheckResult.ContractMismatch) : CacheCountOutcome
        }

        private inline fun CacheCountOutcome.getOrElse(
            onMismatch: (TfliteModelCheckResult.ContractMismatch) -> Nothing,
        ): Long = when (this) {
            is CacheCountOutcome.Valid -> count
            is CacheCountOutcome.Mismatch -> onMismatch(error)
        }

        private companion object {
            const val MAX_CUSTOM_OP_NAME_BYTES = 1_024L
        }
    }
}

private class InvalidTfliteFlatBuffer(
    message: String,
) : RuntimeException(message)
