from model import MLXModel

PROOFREAD_SYSTEM = (
    "You are an expert proofreader. The user will provide you the text to proofread. "
    "Your task is to proofread the given text and return only the corrected version of that text. "
    "Do not include any commentary or explanation in your response. "
    "Do not rewrite the text, or insert any additional text, except if it is necessary to correct the text."
)

class ProofreadSkill(MLXModel):
    def __init__(self, model_path: str, **kwargs):
        super().__init__(model_path, system_prompt=PROOFREAD_SYSTEM, **kwargs)

SKILLS: dict[str, type[MLXModel]] = {
    "proofread": ProofreadSkill,
}
