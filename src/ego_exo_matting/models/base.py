from contextlib import AbstractContextManager
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from ego_exo_matting.datasets import Video


class PropagationSession(Protocol):
    def propagate(
        self, *, start: int, end: int, mask: NDArray[np.bool_]
    ) -> dict[int, NDArray[np.float32]]:
        """Fresh independent tracking pass; return logits at every index from start to end.

        The video is fixed for the session. Indices are local positions in that video.
        Previous prompts and predictions must not condition subsequent passes.
        """
        ...


class PropagationModel(Protocol):
    def open(self, video: Video) -> AbstractContextManager[PropagationSession]: ...
