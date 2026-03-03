from typing import Dict, Iterable


class ModelAdapter:
    """Base interface for model adapters.

    Subclasses should implement load() and generate().
    """

    def __init__(self, args):
        self.args = args

    def load(self) -> None:
        raise NotImplementedError

    def generate(self, sample: Dict) -> str:
        """Return model response string for a sample.

        sample keys: video_path, question, options, data_type, task_type, benchmark, ...
        """
        raise NotImplementedError

    def iter_samples(self, samples: Iterable[Dict]) -> Iterable[Dict]:
        for sample in samples:
            yield sample
