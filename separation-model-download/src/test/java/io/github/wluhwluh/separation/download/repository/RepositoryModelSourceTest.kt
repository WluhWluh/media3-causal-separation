package io.github.wluhwluh.separation.download.repository

import android.net.Uri
import io.github.wluhwluh.separation.core.model.ResolvedModelPayload
import io.github.wluhwluh.separation.core.model.SessionCreationException
import io.github.wluhwluh.separation.core.model.SessionCreationFailureReason
import io.github.wluhwluh.separation.download.model.HashMatchStatus
import io.github.wluhwluh.separation.download.model.LocalModelState
import io.github.wluhwluh.separation.download.model.ModelTransferState
import io.github.wluhwluh.separation.download.model.PinnedReleaseModelSpec
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class RepositoryModelSourceTest {

    private class FakeRepository(
        var currentState: LocalModelState,
    ) : SourceSeparationModelRepository {
        override val pinnedSpec: PinnedReleaseModelSpec? = null
        override val transferState: StateFlow<ModelTransferState> =
            MutableStateFlow(ModelTransferState.Idle)

        override suspend fun inspectLocalModel(): LocalModelState = currentState
        override suspend fun downloadOfficialModel() =
            Result.failure<LocalModelState.Present>(UnsupportedOperationException())
        override suspend fun downloadModelFromUrl(url: String) =
            Result.failure<LocalModelState.Present>(UnsupportedOperationException())
        override suspend fun importLocalModel(uri: Uri) =
            Result.failure<LocalModelState.Present>(UnsupportedOperationException())
        override fun cancelTransfer() = Unit
        override suspend fun deleteLocalModel() {
            currentState = LocalModelState.Missing
        }
    }

    @Test
    fun resolveReturnsFilePathWhenModelIsPresent() = runBlocking {
        val modelFile = File("fake-model.tflite")
        val repo = FakeRepository(
            LocalModelState.Present(
                file = modelFile,
                byteSize = 1_650_896L,
                sha256 = "0".repeat(64),
                hashMatchStatus = HashMatchStatus.NO_PINNED_SPEC,
            ),
        )
        val source = RepositoryModelSource(repo)

        val payload = source.resolve()
        assertTrue(payload is ResolvedModelPayload.FilePath)
        assertEquals(modelFile, (payload as ResolvedModelPayload.FilePath).file)
    }

    @Test
    fun resolveThrowsModelFileMissingWhenRepositoryIsEmpty() = runBlocking {
        val repo = FakeRepository(LocalModelState.Missing)
        val source = RepositoryModelSource(repo)

        val error = runCatching { source.resolve() }.exceptionOrNull() as? SessionCreationException
        assertEquals(SessionCreationFailureReason.MODEL_FILE_MISSING, error?.reason)
    }
}
