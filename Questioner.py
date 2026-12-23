from abc import ABC, abstractmethod
import numpy as np
from utils import ClientBasedLLM
from retrying import retry
import time

# Example of a questioner prompt
QUESTIONER_EXAMPLE_PROMPT = (
    "An oracle has a fixed target image and has given you this description of the object in the target image: {TARGET_DESCRIPTION}. "
    "You are given the above image, which may or may not picturing the same object as the target image owned by the oracle. Your goal is to decide whether the "
    "image that you see corresponds to the same image target image owned by the oracle. "
    "Use, to guide your decision, the description of the object, the give image, and, if they exists, the questions that you previously asked to the oracle "
    "and the associated answers. Provide a reasoning about your conclusion, or why you are uncertain and asked a question. "
    "If you are sure that the two image match, return the score 2, if you are sure that they don't match, return "
    "the score 0. If you are unsure either way, return the score 1 and ask an informative question to the oracle about what it might appears in the target image, "
    "to dispel your doubts. You can always trust the oracle's answers and the initial description. Do not ask questions that can be directly answered by "
    "reading the initial description, or questions about the image that you are provided. Be careful: the target image and the given image might differ only in some small details, "
    "like the color of the object, its texture, or the presence of other objects. For example, the target image might picture a bed with a blue comforter, "
    "and the given image a bed with a red comforter, or a blue bed but with a white comforter. "
    "The image might have distortions or digital artifacts: *NEVER* mention them in the question. Prefer asking question if the description is very generic. "
    "Strictly follow this output format: "
    "<motivation>Your reasoning here (under 60 words, do NOT use double quotes \")</motivation><score>0, 1, or 2</score><question>Your question or '' (if score is not 1)</question>"
)


def _validate_observation(observation):
    assert isinstance(observation["image"], np.ndarray) and (
        not observation["answer"] or isinstance(observation["answer"], str)
    ), (
        "Wrong observation format: it must be a dictionary with keys 'image' and 'answer', where 'answer' is a numpy array and 'answer' is either a string or None"
    )
    assert (
        len(observation["image"].shape) == 3 and observation["image"].shape[2] == 3
    ), "Wrong image format: must be a numpy array of shape (H,W,3) --- an rgb image."


class QuestionerInterface(ABC):
    """Base interface for questioners."""

    def __init__(self, info, *args):
        self.info = info  # required info like the task description
        self.target_description = info["target_description"]

    @abstractmethod
    def ask_or_conclude(self, observation):
        pass

    def add_answer(self, answer):
        self.answers.append(answer)

    def reset_questions(self):
        self.questions = []
        self.answers = []

    def reset_time(self):
        self.time_required = 0


class QuestionerLocalVLM(QuestionerInterface):
    """Simple class that can use a local VLM (run via VLLM) as the questioner."""

    def __init__(self, info, model_id: str):
        # info will contain the target object description: info["target_description"]
        # This is also saved in self.target_description
        super().__init__(info)
        self.client = ClientBasedLLM(model_id=model_id)  # Handle the VLLM connection
        self.questions = []
        self.reasonings = []
        self.answers = []
        self.time_required = 0
        self.n_questions = 0

    @retry(
        stop_max_attempt_number=5,
        wait_exponential_multiplier=2000,
        wait_exponential_max=60000,
    )
    def ask_or_conclude(self, observation):
        _validate_observation(observation)
        start_time = time.time()

        # Define `prompt_to_use`` and other stuff here. The prompt can ask the model to evaluate the observation vs the description,
        # in order to reason about it and conclude (or not) whether the object in the image matches the description.
        prompt_to_use = "TODO"  # TODO:

        # prompt_to_use = QUESTIONER_EXAMPLE_PROMPT.format(TARGET_DESCRIPTION=self.target_description)

        response = self.client.ask(
            prompt=prompt_to_use,
            images=[observation["image"]],
        )

        end_time = time.time()

        # Parse and return a question or a conclusion
        ## Return either (if uncertain whether the observation corresponds to the target description or not)
        # return dict(question=question, conclusion=None, reasoning=reasoning)
        ## if certain that is a match
        # return dict(question=None, conclusion=1, reasoning=reasoning)
        ## or if certaint that is NOT a match
        # return dict(question=None, conclusion=0, reasoning=reasoning)
        raise NotImplementedError("Impement this function.")


class YourQuestioner(QuestionerInterface):
    def __init__(self, info, *args):
        super().__init__(info)
        raise NotImplementedError("No questioner implementation configured.")

    def ask_or_conclude(self, observation):
        _validate_observation(observation)
        ## Return either (if uncertain whether the observation corresponds to the target description or not)
        # return dict(question=question, conclusion=None, reasoning=reasoning)
        ## if certain that is a match
        # return dict(question=None, conclusion=1, reasoning=reasoning)
        ## or if certaint that is NOT a match
        # return dict(question=None, conclusion=0, reasoning=reasoning)
