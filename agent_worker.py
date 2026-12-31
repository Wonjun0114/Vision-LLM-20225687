import base64
import json
import os
import re
import select
import subprocess
import sys

from llama_cpp import Llama
from llama_cpp.llama_chat_format import Gemma4ChatHandler

# =========================
# 경로 및 설정
# =========================
GEMMA_MODEL_PATH = "src/models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf"
MMPROJ_PATH = "src/models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf"

IMAGE_PATH = "src/output/vision_output.jpg"
JSON_PATH = "src/output/vision_data.json"

AUDIO_OUTPUT_FILE = "src/audio/response.wav"
PIPER_PYTHON = ".piper_venv/bin/python"
PIPER_MODEL = "src/models/Piper/ko_KR-kss-medium.onnx"

CONTEXT_WINDOW = 2048
MAX_TOKENS = 200
MEMORY_TURNS = 2


# =========================
# TTS 출력
# =========================
def clean_text_for_tts(text: str) -> str:
    """Piper TTS가 자연스럽게 읽도록 마크다운 기호 제거"""
    text = re.sub(r"[*#`>_~]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def text_to_speech(text: str):
    cleaned = clean_text_for_tts(text)
    if not cleaned:
        return

    print(f"[TTS 출력] {cleaned}")
    subprocess.run(
        [
            PIPER_PYTHON, "-m", "piper",
            "-m", PIPER_MODEL,
            "-f", AUDIO_OUTPUT_FILE,
            "--", cleaned,
        ],
        check=True,
    )
    subprocess.run(["aplay", "-q", AUDIO_OUTPUT_FILE], check=True)


# =========================
# Summary Memory 클래스
# =========================
class SummaryMemory:
    def __init__(self, llm: Llama, max_turns: int = 2):
        self.llm = llm
        self.max_turns = max_turns
        self.summary = ""
        self.recent_history = []

    def build_messages(self, base_system_prompt: str, current_user_content):
        system_content = base_system_prompt
        if self.summary:
            system_content += f"\n\n[이전 번역 및 대화 요약]\n{self.summary}"

        messages = [{"role": "system", "content": system_content}]
        messages.extend(self.recent_history)
        messages.append({"role": "user", "content": current_user_content})
        return messages

    def add_turn(self, user_text: str, assistant_text: str):
        self.recent_history.append({"role": "user", "content": user_text})
        self.recent_history.append({"role": "assistant", "content": assistant_text})

        if len(self.recent_history) > self.max_turns * 2:
            oldest_user = self.recent_history.pop(0)
            oldest_assistant = self.recent_history.pop(0)
            self._update_summary(oldest_user["content"], oldest_assistant["content"])

    def _update_summary(self, old_user: str, old_assistant: str):
        prev = self.summary if self.summary else "없음"
        prompt = (
            "다음 기존 요약과 새 대화를 합쳐 핵심 번역 내용만 "
            "한국어 2~3문장으로 짧게 요약하시오.\n\n"
            f"[기존 요약]\n{prev}\n\n"
            f"[새 대화]\n사용자: {old_user}\nAI: {old_assistant}\n\n요약:"
        )
        res = self.llm.create_chat_completion(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=120,
            temperature=0.3,
        )
        self.summary = res["choices"][0]["message"]["content"].strip()
        print(f"\n[Memory 요약 갱신]\n{self.summary}\n")


# =========================
# Gemma 추론 함수
# =========================
def translate_image(llm: Llama, memory: SummaryMemory, image_path: str, json_path: str) -> str:
    obj_class = "문서 또는 화면"
    if os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                obj_class = data.get("selected_object", {}).get("class", obj_class)
        except Exception:
            pass

    with open(image_path, "rb") as f:
        image_base64 = base64.b64encode(f.read()).decode("utf-8")
    image_data = "data:image/jpeg;base64," + image_base64

    system_prompt = (
        "너는 실시간 외국어 통역 AI 비서다.\n"
        "Instruction: 이미지 속 외국어 텍스트를 정확히 읽고 자연스러운 한국어로 번역하시오.\n"
        "Constraint: 이미지에 없는 내용은 추측하지 말고, 글자가 보이지 않으면 '글자가 잘 보이지 않습니다.'라고 답하시오.\n"
        "Output Format: 음성으로 읽기 좋게 마크다운 없이 한국어 3문장 이내로 답하시오."
    )

    user_content = [
        {
            "type": "text",
            "text": f"카메라에 비춘 {obj_class} 속 외국어 내용을 한국어로 번역해서 읽어줘.",
        },
        {
            "type": "image_url",
            "image_url": {"url": image_data},
        },
    ]

    messages = memory.build_messages(system_prompt, user_content)
    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=MAX_TOKENS,
        temperature=0.3,
    )
    answer = response["choices"][0]["message"]["content"].strip()

    memory.add_turn(f"[{obj_class} 이미지 외국어 번역 요청]", answer)
    return answer


def answer_followup(llm: Llama, memory: SummaryMemory, question: str) -> str:
    system_prompt = (
        "너는 실시간 외국어 통역 AI 비서다.\n"
        "Instruction: 이전 번역 내용과 요약을 참고하여 사용자의 질문에 답하시오.\n"
        "Output Format: 음성으로 읽기 좋게 마크다운 없이 한국어 2~3문장으로 간결하게 답하시오."
    )

    messages = memory.build_messages(system_prompt, question)
    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=MAX_TOKENS,
        temperature=0.5,
    )
    answer = response["choices"][0]["message"]["content"].strip()
    memory.add_turn(question, answer)
    return answer


def main():
    os.makedirs("src/audio", exist_ok=True)
    os.makedirs("src/output", exist_ok=True)

    print("[Agent] Gemma 4 멀티모달 모델 로딩 중...")
    chat_handler = Gemma4ChatHandler(clip_model_path=MMPROJ_PATH)
    llm = Llama(
        model_path=GEMMA_MODEL_PATH,
        chat_handler=chat_handler,
        n_gpu_layers=-1,
        n_ctx=CONTEXT_WINDOW,
        n_batch=32,
        n_ubatch=32,
        verbose=False,
    )
    memory = SummaryMemory(llm, max_turns=MEMORY_TURNS)

    last_modified = os.path.getmtime(IMAGE_PATH) if os.path.exists(IMAGE_PATH) else 0.0

    print("\n=== Agent Worker 준비 완료 (카메라 + 스피커 모드) ===")
    print("- 카메라에 책/스마트폰을 비추면 자동 번역 후 스피커로 출력됩니다.")
    print("- 추가 질문은 이 터미널에 직접 입력하고 Enter를 누르세요. (종료: q)")

    while True:
        # 1. Vision 프로세스가 새 ROI 이미지를 저장했는지 확인
        if os.path.exists(IMAGE_PATH):
            current_modified = os.path.getmtime(IMAGE_PATH)
            if current_modified != last_modified:
                last_modified = current_modified
                print("\n[Agent] 새 이미지 감지 -> 번역 시작")

                translation = translate_image(llm, memory, IMAGE_PATH, JSON_PATH)
                print(f"\n[Gemma 번역]\n{translation}\n")
                text_to_speech(translation)
                print("[대기 중] 새 물체를 비추거나 터미널에 질문을 입력하세요.")

        # 2. 터미널 텍스트 입력 확인 (비동기)
        ready, _, _ = select.select([sys.stdin], [], [], 0.1)
        if ready:
            question = sys.stdin.readline().strip()
            if question.lower() in {"q", "quit", "exit", "종료"}:
                print("Agent Worker를 종료합니다.")
                break
            if question:
                reply = answer_followup(llm, memory, question)
                print(f"\n[Gemma 답변]\n{reply}\n")
                text_to_speech(reply)
                print("[대기 중] 새 물체를 비추거나 터미널에 질문을 입력하세요.")


if __name__ == "__main__":
    main()