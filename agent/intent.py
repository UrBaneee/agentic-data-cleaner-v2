# agent/intent.py

class CleaningIntent:
    """
    High-level intent inferred from dataset.
    """

    def __init__(self, dataset_path: str, detected_issues: list[str]):
        self.dataset_path = dataset_path
        self.detected_issues = detected_issues

    @classmethod
    def from_dataset(cls, dataset_path: str) -> "CleaningIntent":
        """
        MVP heuristic intent inference.
        Later this can be LLM-based.
        """
        # MVP: hard-coded heuristic
        detected_issues = [
            "missing_values",
            "schema_inconsistency",
        ]
        return cls(
            dataset_path=dataset_path,
            detected_issues=detected_issues,
        )

    def to_dict(self):
        return {
            "dataset_path": self.dataset_path,
            "detected_issues": self.detected_issues,
        }
